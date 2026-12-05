#include "pgauss/pg_num.h"
#include "pgauss/pg_text.h"
#include <math.h>
#include <stdint.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <strings.h>
#include <sys/stat.h>
#include <unistd.h>

static inline int isd(char c) { return c >= '0' && c <= '9'; }
static inline int isws(char c) { return c == ' ' || (c >= 9 && c <= 13); }

double pg_pf(const char *s, size_t n) {
    while (n && isws(*s)) s++, n--;
    while (n && isws(s[n - 1])) n--;
    if (!n) return NAN;
    const char *next;
    const double v = pg_atod(s, s + n, &next);
    if (next == s + n) return v;
    /* inf, nan and the like */
    char b[32], *e;
    if (n >= sizeof(b)) return NAN;
    memcpy(b, s, n);
    b[n] = 0;
    const double w = strtod(b, &e);
    return *e || memchr(b, 'x', n) ? NAN : w;
}
size_t pg_numlen(const char *s, const char *end) {
    const char *p = s;
    if (p < end && (*p == '-' || *p == '+')) p++;
    if (p < end && isd(*p)) {
        while (p < end && isd(*p)) p++;
        if (p < end && *p == '.') { p++; while (p < end && isd(*p)) p++; }
    } else if (p + 1 < end && *p == '.' && isd(p[1])) {
        p++;
        while (p < end && isd(*p)) p++;
    } else return 0;
    if (p < end && (*p == 'D' || *p == 'E' || *p == 'd' || *p == 'e')) {
        const char *q = p + 1;
        if (q < end && (*q == '-' || *q == '+')) q++;
        if (q < end && isd(*q)) { while (q < end && isd(*q)) q++; p = q; }
    }
    return (size_t)(p - s);
}
int pg_isnum(const char *s, size_t n) { return n && pg_numlen(s, s + n) == n; }
int pg_isdigits(const char *s, size_t n) {
    for (size_t i = 0; i < n; i++) if (!isd(s[i])) return 0;
    return n > 0;
}
int pg_isint(const char *s, size_t n) {
    if (n && (*s == '-' || *s == '+')) s++, n--;
    return pg_isdigits(s, n);
}
int pg_nums(const char *s, size_t n, double *out, int cap) {
    const char *p = s, *e = s + n;
    int k = 0;
    while (p < e && k < cap) {
        size_t m = pg_numlen(p, e);
        if (m) { out[k++] = pg_pf(p, m); p += m; } else p++;
    }
    return k;
}
pg_val *pg_numvec(pg_arena *a, const char *s, size_t n) {
    double local[64], *x = local;
    size_t cap = 64, k = 0;
    const char *p = s, *e = s + n;
    while (p < e) {
        size_t m = pg_numlen(p, e);
        if (!m) { p++; continue; }
        if (k == cap) {
            double *g = pg_tmalloc(cap * 2 * sizeof(double));
            memcpy(g, x, k * sizeof(double));
            x = g; cap *= 2;
        }
        x[k++] = pg_pf(p, m);
        p += m;
    }
    return pg_vec(a, x, k, 0);
}
int pg_words(const char *s, size_t n, pg_span *out, int cap) {
    int k = 0;
    size_t i = 0;
    while (i < n) {
        while (i < n && isws(s[i])) i++;
        if (i >= n) break;
        size_t b = i;
        while (i < n && !isws(s[i])) i++;
        if (k < cap) out[k] = (pg_span){s + b, i - b};
        k++;
    }
    return k;
}
pg_span pg_strip(const char *s, size_t n) {
    while (n && isws(*s)) s++, n--;
    while (n && isws(s[n - 1])) n--;
    return (pg_span){s, n};
}
int pg_starts(pg_span s, const char *p) { size_t m = strlen(p); return s.n >= m && !memcmp(s.s, p, m); }
int pg_eq(pg_span s, const char *lit) { return strlen(lit) == s.n && !memcmp(s.s, lit, s.n); }
int pg_ieq(const char *a, const char *b) { return !strcasecmp(a, b); }
void pg_lower(char *s) { for (; *s; s++) if (*s >= 'A' && *s <= 'Z') *s += 32; }

static int rarity(unsigned char c) {
    if (c == ' ') return 0;
    if (isd((char)c) || c == '.' || c == '-') return 1;
    if (c && strchr("etaoinsr", c)) return 2;
    if (c >= 'a' && c <= 'z') return 4;
    return 6;
}
typedef unsigned char v16b __attribute__((vector_size(16)));
const char *pg_memfind(const char *s, size_t n, const char *needle) {
    size_t m = strlen(needle), off = 0;
    if (!m) return s;
    if (m > n) return NULL;
    for (size_t i = 1; i < m; i++) if (rarity((unsigned char)needle[i]) > rarity((unsigned char)needle[off])) off = i;
    size_t from = 0;
    if (m > 1 && n >= m + 63) {
        const size_t two = off == m - 1 ? 0 : m - 1;
        const v16b x = (v16b){0} + (unsigned char)needle[off], y = (v16b){0} + (unsigned char)needle[two];
        for (; from + 63 <= n - m; from += 64) {
            const char *at = s + from;
            v16b hit[4];
            for (int q = 0; q < 4; q++) {
                v16b a, b;
                memcpy(&a, at + 16 * q + off, 16);
                memcpy(&b, at + 16 * q + two, 16);
                hit[q] = (v16b)((a == x) & (b == y));
            }
            uint64_t u[2];
            v16b any = hit[0] | hit[1] | hit[2] | hit[3];
            memcpy(u, &any, 16);
            if (!(u[0] | u[1])) continue;
            for (int h = 0; h < 8; h++) {
                uint64_t bits;
                memcpy(&bits, (const char *)hit + 8 * h, 8);
                for (bits &= 0x8080808080808080ull; bits; bits &= bits - 1) {
                    const char *q = at + 8 * h + __builtin_ctzll(bits) / 8;
                    if (!memcmp(q, needle, m)) return q;
                }
            }
        }
        if (from > n - m) return NULL;
    }
    const char *p = s + from + off, *end = s + n - m + off + 1;
    while (p < end) {
        p = memchr(p, needle[off], (size_t)(end - p));
        if (!p) return NULL;
        if (!memcmp(p - off, needle, m)) return p - off;
        p++;
    }
    return NULL;
}
const char *pg_rfind(const char *s, size_t n, const char *needle) {
    size_t m = strlen(needle);
    if (!m) return s + n;
    if (m > n) return NULL;
    size_t off = 0;
    for (size_t i = 1; i < m; i++) if (rarity((unsigned char)needle[i]) > rarity((unsigned char)needle[off])) off = i;
    size_t end = n - m + 1;
    if (m > 1 && end >= 64) {
        const size_t two = off == m - 1 ? 0 : m - 1;
        const v16b x = (v16b){0} + (unsigned char)needle[off], y = (v16b){0} + (unsigned char)needle[two];
        while (end >= 64) {
            size_t base = end - 64;
            const char *at = s + base;
            v16b hit[4];
            for (int q = 0; q < 4; q++) {
                v16b a, b;
                memcpy(&a, at + 16 * q + off, 16);
                memcpy(&b, at + 16 * q + two, 16);
                hit[q] = (v16b)((a == x) & (b == y));
            }
            uint64_t u[2];
            v16b any = hit[0] | hit[1] | hit[2] | hit[3];
            memcpy(u, &any, 16);
            if (u[0] | u[1]) {
                for (int h = 7; h >= 0; h--) {
                    uint64_t bits;
                    memcpy(&bits, (const char *)hit + 8 * h, 8);
                    bits &= 0x8080808080808080ull;
                    while (bits) {
                        int lead = __builtin_clzll(bits);
                        int lane = 7 - (lead / 8);
                        const char *q = at + 8 * h + lane;
                        if (!memcmp(q, needle, m)) return q;
                        bits &= ~(0x80ull << (lane * 8));
                    }
                }
            }
            end = base;
        }
    }
    for (size_t i = end; i-- > 0;)
        if (s[i + off] == needle[off] && !memcmp(s + i, needle, m)) return s + i;
    return NULL;
}
int pg_contains(const char *s, size_t n, const char *needle) { return pg_memfind(s, n, needle) != NULL; }
char *pg_collapse(pg_arena *a, const char *s, size_t n) {
    char *out = pg_alloc(a, n + 1), *q = out;
    pg_span t = pg_strip(s, n);
    for (size_t i = 0; i < t.n; i++) {
        if (isws(t.s[i])) { if (q > out && q[-1] != ' ') *q++ = ' '; }
        else *q++ = t.s[i];
    }
    *q = 0;
    return out;
}
pg_text pg_index(pg_arena *a, const char *s, size_t n) {
    size_t cap = n / 32 + 64, count = 0;
    size_t *tmp = pg_tmalloc(cap * sizeof(size_t));
    for (const char *p = s, *e = s + n; p < e;) {
        if (count + 2 >= cap) { cap *= 2; tmp = pg_trealloc(tmp, cap * sizeof(size_t)); }
        tmp[count++] = (size_t)(p - s);
        const char *q = memchr(p, '\n', (size_t)(e - p));
        if (!q) break;
        p = q + 1;
    }
    tmp[count] = n + (n && s[n - 1] == '\n' ? 0 : 1);
    size_t *off = pg_alloc(a, (count + 1) * sizeof(size_t));
    memcpy(off, tmp, (count + 1) * sizeof(size_t));
    pg_tfree(tmp);
    return (pg_text){s, n, off, count};
}
pg_span pg_line(const pg_text *t, size_t i) {
    if (i >= t->nl) return (pg_span){t->s + t->n, 0};
    return (pg_span){t->s + t->off[i], t->off[i + 1] - t->off[i] - 1};
}
size_t pg_lineno(const pg_text *t, size_t offset) {
    size_t lo = 0, hi = t->nl;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (t->off[mid] <= offset) lo = mid + 1; else hi = mid;
    }
    /* a newline belongs to the line it ends */
    return lo ? lo : 1;
}
char *pg_slurp(pg_arena *a, const char *path, size_t *len) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) || S_ISDIR(st.st_mode)) { close(fd); return NULL; }
    size_t cap = st.st_size > 0 ? (size_t)st.st_size + 1 : 1 << 16, n = 0;
    char *b = pg_alloc_raw(a, cap);
    for (;;) {
        if (n + 1 >= cap) {
            char probe;
            ssize_t r = read(fd, &probe, 1);
            if (r <= 0) break;
            b = pg_grow(a, b, cap, cap * 2);
            cap *= 2;
            b[n++] = probe;
            continue;
        }
        ssize_t r = read(fd, b + n, cap - 1 - n);
        if (r < 0) { close(fd); return NULL; }
        if (!r) break;
        n += (size_t)r;
    }
    close(fd);
    char *cr = memchr(b, '\r', n);
    if (cr) {
        char *w = cr, *e = b + n;
        for (char *p = cr; p < e; p++) {
            if (*p == '\r') { *w++ = '\n'; if (p + 1 < e && p[1] == '\n') p++; }
            else *w++ = *p;
        }
        n = (size_t)(w - b);
    }
    b[n] = 0;
    if (len) *len = n;
    return b;
}
pg_val *pg_split_items(pg_arena *a, const char *s, const char *seps) {
    pg_val *out = pg_arr(a);
    int depth = 0;
    size_t b = 0, n = strlen(s);
    for (size_t i = 0; i <= n; i++) {
        int end = i == n;
        if (!end) depth += (s[i] == '(') - (s[i] == ')');
        int sep = !end && (seps ? strchr(seps, s[i]) != NULL : isws(s[i]));
        if (end || (sep && depth == 0)) {
            if (i > b) pg_push(a, out, pg_strn(a, s + b, i - b));
            b = i + 1;
        }
    }
    return out;
}
const char *pg_unwrap(pg_arena *a, const char *s) {
    size_t n = strlen(s);
    return n >= 2 && s[0] == '(' && s[n - 1] == ')' ? pg_dup(a, s + 1, n - 2) : s;
}
long pg_balanced(const char *s, size_t n, size_t start) {
    int depth = 0;
    for (size_t i = start; i < n; i++) {
        depth += (s[i] == '(') - (s[i] == ')');
        if (depth == 0) return (long)i + 1;
    }
    return -1;
}
static const char *greek(unsigned cp) {
    static const char *const g[] = {"alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota",
        "kappa", "lamda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "sigma", "tau", "upsilon", "phi", "chi",
        "psi", "omega"};
    if (cp >= 0x391 && cp <= 0x3a9) return g[cp - 0x391];
    if (cp >= 0x3b1 && cp <= 0x3c9) return g[cp - 0x3b1];
    return NULL;
}
char *pg_identifier(pg_arena *a, const char *name) {
    size_t n = strlen(name);
    char *out = pg_alloc(a, 12 * n + 8), *q = out;
#define EMIT(str) for (const char *e_ = (str); *e_; e_++) { if (*e_ != '-' || (q > out && q[-1] != '-')) *q++ = *e_; }
    while (*name == '%') name++;
    for (const unsigned char *p = (const unsigned char *)name; *p; p++) {
        unsigned c = *p;
        if (c == '+') { EMIT("-plus-"); }
        else if (c == '*') { EMIT("-star-"); }
        else if (c < 128) {
            if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z')) { *q++ = (char)c; }
            else if (c >= 'A' && c <= 'Z') { *q++ = (char)(c + 32); }
            else { EMIT("-"); }
        } else {
            const char *g = NULL;
            if ((c & 0xe0) == 0xc0 && p[1]) { g = greek((c & 31) << 6 | (p[1] & 63)); p++; }
            else while ((p[1] & 0xc0) == 0x80) p++;
            EMIT("-"); if (g) { EMIT(g); EMIT("-"); }
        }
    }
    if (q > out && q[-1] == '-') q--;
    *q = 0;
    return out;
#undef EMIT
}
pg_matrix pg_blocked_matrix(pg_arena *a, const pg_text *t, size_t start, int rows, int cols, int symmetric) {
    typedef struct { int r, c; double v; } ent;
    ent *es = NULL;
    size_t ne = 0, cap = 0;
    int *active = NULL, na = 0, acap = 0, nlab = 0, labcap = 0;
    const char **labels = NULL;
    pg_span *w = NULL;
    int wcap = 0, observed = 0, waiting = 4;
    size_t i = start;
    while (i < t->nl) {
        pg_span line = pg_line(t, i);
        int nw = pg_words(line.s, line.n, w, wcap);
        if (nw > wcap) { wcap = nw * 2; w = pg_trealloc(w, (size_t)wcap * sizeof(*w)); pg_words(line.s, line.n, w, wcap); }
        int alld = nw > 0;
        for (int k = 0; k < nw && alld; k++) alld = pg_isdigits(w[k].s, w[k].n);
        if (alld) {
            if (nw > acap) { acap = nw * 2; active = pg_trealloc(active, (size_t)acap * sizeof(int)); }
            for (int k = 0; k < nw; k++) active[k] = atoi(w[k].s);
            na = nw; waiting = 0; i++;
            continue;
        }
        /* a row: ^\s*(\d+)\s+ then decimals */
        const char *p = line.s, *e = line.s + line.n;
        while (p < e && isws(*p)) p++;
        const char *d = p;
        while (p < e && isd(*p)) p++;
        int row = p > d && p < e && isws(*p);
        int rownum = row ? atoi(d) : 0;
        while (row && p < e && isws(*p)) p++;
        double vals[64];
        int nv = 0;
        const char *rest = p, *firstv = NULL;
        if (row) {
            for (const char *q = rest; q < e;) {
                size_t m = pg_numlen(q, e);
                /* decimals only: a point is required */
                int point = 0;
                if (m) for (size_t k = 0; k < m; k++) { if (q[k] == '.') point = 1; if ((q[k] | 32) == 'e' || (q[k] | 32) == 'd') break; }
                if (m && point) { if (!firstv) firstv = q; if (nv < 64) vals[nv] = pg_pf(q, m); nv++; q += m; }
                else q += m ? m : 1;
            }
        }
        if (row && na && nv) {
            if (nv > na) break;
            for (int k = 0; k < nv && k < 64; k++) {
                if (ne + 2 > cap) { cap = cap * 2 + 256; es = pg_trealloc(es, cap * sizeof(*es)); }
                es[ne++] = (ent){rownum, active[k], vals[k]};
                if (symmetric) es[ne++] = (ent){active[k], rownum, vals[k]};
            }
            if (rownum > 0 && rownum < 1000000) {
                if (rownum > labcap) {
                    int nc = rownum * 2 + 16;
                    labels = pg_trealloc(labels, (size_t)nc * sizeof(*labels));
                    for (int k = labcap; k < nc; k++) labels[k] = NULL;
                    labcap = nc;
                }
                pg_span lab = pg_strip(rest, (size_t)(firstv - rest));
                labels[rownum - 1] = pg_dup(a, lab.s, lab.n);
                if (rownum > nlab) nlab = rownum;
            }
            observed = 1; waiting = 4; i++;
            continue;
        }
        if (na && waiting < 3 && !row) { waiting++; i++; continue; }
        if (observed) break;
        int text = line.n > 0;
        for (size_t k = 0; k < line.n && text; k++) {
            char c = line.s[k];
            text = isws(c) || isd(c) || ((c | 32) >= 'a' && (c | 32) <= 'z') || (c && strchr("()+*.,=-", c));
        }
        if (!nw || pg_contains(line.s, line.n, "Eigenvalues") || text) {
            i++;
            if (i - start > 6 && !observed) break;
            continue;
        }
        break;
    }
    pg_matrix out = {0};
    out.end = i;
    if (ne) {
        int mr = 0, mc = 0;
        for (size_t k = 0; k < ne; k++) { if (es[k].r > mr) mr = es[k].r; if (es[k].c > mc) mc = es[k].c; }
        out.rows = rows ? rows : mr;
        out.cols = cols ? cols : mc;
        size_t total = (size_t)out.rows * (size_t)out.cols;
        out.m = pg_alloc(a, total * sizeof(double));
        for (size_t k = 0; k < total; k++) out.m[k] = NAN;
        for (size_t k = 0; k < ne; k++)
            if (es[k].r >= 1 && es[k].r <= out.rows && es[k].c >= 1 && es[k].c <= out.cols)
                out.m[(size_t)(es[k].r - 1) * (size_t)out.cols + (size_t)(es[k].c - 1)] = es[k].v;
        out.labels = pg_alloc(a, (size_t)out.rows * sizeof(char *));
        for (int k = 0; k < out.rows && k < nlab; k++) out.labels[k] = labels[k];
    }
    pg_tfree(es); pg_tfree(active); pg_tfree(labels); pg_tfree(w);
    return out;
}

#define ROR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
static void sha_block(uint32_t h[8], const unsigned char *p) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98,
        0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8,
        0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819,
        0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t w[64], v[8];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)p[4 * i] << 24 | (uint32_t)p[4 * i + 1] << 16 | (uint32_t)p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 64; i++)
        w[i] = w[i - 16] + (ROR(w[i - 15], 7) ^ ROR(w[i - 15], 18) ^ (w[i - 15] >> 3)) + w[i - 7] +
               (ROR(w[i - 2], 17) ^ ROR(w[i - 2], 19) ^ (w[i - 2] >> 10));
    memcpy(v, h, 32);
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = v[7] + (ROR(v[4], 6) ^ ROR(v[4], 11) ^ ROR(v[4], 25)) + ((v[4] & v[5]) ^ (~v[4] & v[6])) + K[i] + w[i];
        uint32_t t2 = (ROR(v[0], 2) ^ ROR(v[0], 13) ^ ROR(v[0], 22)) + ((v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]));
        memmove(v + 1, v, 28);
        v[4] += t1;
        v[0] = t1 + t2;
    }
    for (int i = 0; i < 8; i++) h[i] += v[i];
}
void pg_sha256(const void *data, size_t n, char hex[65]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const unsigned char *p = data;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) sha_block(h, p + i);
    unsigned char tail[128] = {0};
    size_t r = n - i, len = r + 9 > 64 ? 128 : 64;
    memcpy(tail, p + i, r);
    tail[r] = 0x80;
    uint64_t bits = (uint64_t)n * 8;
    for (int k = 0; k < 8; k++) tail[len - 1 - k] = (unsigned char)(bits >> (8 * k));
    sha_block(h, tail);
    if (len == 128) sha_block(h, tail + 64);
    for (int k = 0; k < 8; k++) snprintf(hex + 8 * k, 9, "%08x", h[k]);
}
