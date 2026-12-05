#include "log.h"
#include "pgauss/pg_route.h"
#include "pgauss/pg_tbl.h"
#include <stdio.h>

void pg_find_all(offs *o, const char *s, size_t n, const char *needle) {
    size_t m = strlen(needle);
    const char *p = s, *e = s + n;
    while ((p = pg_memfind(p, (size_t)(e - p), needle))) { offs_push(o, (size_t)(p - s)); p += m ? m : 1; }
}
static void lower_pattern(const char *in, size_t n, char *out) {
    for (size_t i = 0; i < n; i++) {
        out[i] = in[i];
        if (in[i] == '\\' && i + 1 < n) { out[i + 1] = in[i + 1]; i++; continue; }
        if (in[i] == 'P' && i >= 2 && in[i - 1] == '?' && in[i - 2] == '(') continue; /* a named group */
        if (in[i] >= 'A' && in[i] <= 'Z') out[i] = (char)(in[i] + 32);
    }
    out[n] = 0;
}
/* calls f for each top-level alternative of a pattern, lower-cased */
static int branches(const char *pattern, int (*f)(const char *, void *), void *ctx) {
    size_t n = strlen(pattern), b = 0;
    int depth = 0, cls = 0;
    char buf[1024];
    for (size_t i = 0; i <= n; i++) {
        char c = pattern[i];
        if (c == '\\' && i + 1 < n) { i++; continue; }
        if (cls) { if (c == ']') cls = 0; continue; }
        if (c == '[') cls = 1;
        depth += (c == '(') - (c == ')');
        if (i == n || (c == '|' && depth == 0)) {
            if (i - b < sizeof(buf)) {
                lower_pattern(pattern + b, i - b, buf);
                if (f(buf, ctx)) return 1;
            }
            b = i + 1;
        }
    }
    return 0;
}
typedef struct { offs *o; const J *j; } actx;
typedef unsigned char v16c __attribute__((vector_size(16)));
static inline unsigned char tol(unsigned char c) { return (unsigned)(c - 'A') < 26u ? (unsigned char)(c + 32) : c; }
static int ieq(const char *a, const char *b, size_t m) {
    for (size_t i = 0; i < m; i++) if (tol((unsigned char)a[i]) != tol((unsigned char)b[i])) return 0;
    return 1;
}
const char *pg_ifind(const char *s, size_t n, const char *needle) {
    const size_t m = strlen(needle);
    if (!m) return s;
    if (m > n) return NULL;
    size_t off = 0;
    for (size_t i = 0; i < m; i++) if ((unsigned char)needle[i] != ' ') { off = i; break; }
    const unsigned char c0 = tol((unsigned char)needle[off]);
    size_t from = 0;
    if (m > 1 && n >= m + 63) {
        const size_t two = off == m - 1 ? 0 : m - 1;
        const unsigned char c1 = tol((unsigned char)needle[two]);
        const v16c x = (v16c){0} + c0, y = (v16c){0} + c1, d = (v16c){0} + 32, aA = (v16c){0} + 'A', aZ = (v16c){0} + 'Z';
        for (; from + 63 <= n - m; from += 64) {
            const char *at = s + from;
            v16c hit[4];
            for (int q = 0; q < 4; q++) {
                v16c a, b;
                memcpy(&a, at + 16 * q + off, 16);
                memcpy(&b, at + 16 * q + two, 16);
                a |= (v16c)((a >= aA) & (a <= aZ)) & d;
                b |= (v16c)((b >= aA) & (b <= aZ)) & d;
                hit[q] = (v16c)((a == x) & (b == y));
            }
            uint64_t u[2];
            v16c any = hit[0] | hit[1] | hit[2] | hit[3];
            memcpy(u, &any, 16);
            if (!(u[0] | u[1])) continue;
            for (int h = 0; h < 8; h++) {
                uint64_t bits;
                memcpy(&bits, (const char *)hit + 8 * h, 8);
                for (bits &= 0x8080808080808080ull; bits; bits &= bits - 1) {
                    const char *q = at + 8 * h + __builtin_ctzll(bits) / 8;
                    if (ieq(q, needle, m)) return q;
                }
            }
        }
        if (from > n - m) return NULL;
    }
    for (size_t i = from; i <= n - m; i++)
        if (tol((unsigned char)s[i + off]) == c0 && ieq(s + i, needle, m)) return s + i;
    return NULL;
}
void pg_ifind_all(offs *o, const char *s, size_t n, const char *needle) {
    const size_t m = strlen(needle);
    if (!m) return;
    for (const char *p = s, *end = s + n; (p = pg_ifind(p, (size_t)(end - p), needle)); p += m) offs_push(o, (size_t)(p - s));
}
static int all_one(const char *p, void *c) {
    actx *x = c;
    pg_match m;
    for (size_t pos = 0; nxt(pg_rx(p, PG_RE_M | PG_RE_I), x->j->s, x->j->n, &pos, &m);) offs_push(x->o, m.b[0]);
    return 0;
}
static int cmp_size(const void *a, const void *b) {
    size_t x = *(const size_t *)a, y = *(const size_t *)b;
    return (x > y) - (x < y);
}
void pg_isearch_all(offs *o, const J *j, const char *pattern) {
    actx x = {o, j};
    branches(pattern, all_one, &x);
    if (o->n) pg_sort(o->v, o->n, sizeof(size_t), cmp_size);
}
static int has_one(const char *p, void *c) {
    const J *j = c;
    pg_match m;
    return pg_re_search(pg_rx(p, PG_RE_M | PG_RE_I), j->s, j->n, 0, &m);
}
static const uint8_t pg_low_tbl[256] = {
    0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,
    32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,52,53,54,55,56,57,58,59,60,61,62,63,
    64,'a','b','c','d','e','f','g','h','i','j','k','l','m','n','o','p','q','r','s','t','u','v','w','x','y','z',91,92,93,94,95,
    96,97,98,99,100,101,102,103,104,105,106,107,108,109,110,111,112,113,114,115,116,117,118,119,120,121,122,123,124,125,126,127,
    128,129,130,131,132,133,134,135,136,137,138,139,140,141,142,143,144,145,146,147,148,149,150,151,152,153,154,155,156,157,158,159,
    160,161,162,163,164,165,166,167,168,169,170,171,172,173,174,175,176,177,178,179,180,181,182,183,184,185,186,187,188,189,190,191,
    192,193,194,195,196,197,198,199,200,201,202,203,204,205,206,207,208,209,210,211,212,213,214,215,216,217,218,219,220,221,222,223,
    224,225,226,227,228,229,230,231,232,233,234,235,236,237,238,239,240,241,242,243,244,245,246,247,248,249,250,251,252,253,254,255
};
static inline uint32_t mp_hash3(uint8_t a, uint8_t b, uint8_t c) {
    return ((uint32_t)a * 37u ^ (uint32_t)b * 131u ^ (uint32_t)c * 733u) & 8191u;
}
static size_t mp_branch_lit(const char *s, size_t n, char *best, size_t bcap) {
    char cur[256];
    size_t cl = 0, bl = 0;
    int depth = 0, in_cc = 0;
    for (size_t i = 0; i < n; ) {
        char c = s[i];
        if (in_cc) {
            if (c == '\\' && i + 1 < n) { i += 2; continue; }
            if (c == ']') { in_cc = 0; if (i + 1 < n && (s[i + 1] == '?' || s[i + 1] == '*' || s[i + 1] == '+')) i++; }
            i++; continue;
        }
        if (c == '(') { depth++; if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); } cl = 0; i++; continue; }
        if (c == ')') { if (depth > 0) depth--; if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); } cl = 0; i++; continue; }
        if (depth > 0) { i++; continue; }
        if (c == '[') { in_cc = 1; if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); } cl = 0; i++; continue; }
        if (c == '\\' && i + 1 < n) {
            char nx = s[i + 1];
            if (nx == 'd' || nx == 'D' || nx == 'w' || nx == 'W' || nx == 's' || nx == 'S' || nx == 'b' || nx == 'B') {
                if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); }
                cl = 0; i += 2; continue;
            }
            if (i + 2 < n && (s[i + 2] == '?' || s[i + 2] == '*')) {
                if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); }
                cl = 0; i += 3; continue;
            }
            if (cl < sizeof(cur)) cur[cl++] = (char)pg_low_tbl[(unsigned char)nx];
            i += 2; continue;
        }
        if (c == '.' || c == '^' || c == '$' || c == '+' || c == '*' || c == '?' || c == '{' || c == '}') {
            if ((c == '?' || c == '*') && cl > 0) cl--;
            if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); }
            cl = 0; i++; continue;
        }
        if (i + 1 < n && (s[i + 1] == '?' || s[i + 1] == '*')) {
            if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); }
            cl = 0; i += 2; continue;
        }
        if (cl < sizeof(cur)) cur[cl++] = (char)pg_low_tbl[(unsigned char)c];
        i++;
    }
    if (cl > bl) { bl = cl < bcap ? cl : bcap; memcpy(best, cur, bl); }
    return bl;
}
void pg_mp_add(pg_mp *mp, int idx, const char *pattern) {
    if (idx < 0 || idx >= 128) return;
    if (idx + 1 > mp->n) mp->n = idx + 1;
    uint64_t bit = 1ull << (idx & 63);
    int w = idx >> 6;
    const char *p = pattern, *bstart = p;
    int depth = 0, cc = 0;
    for (; ; p++) {
        int end = (*p == 0);
        if (!end && *p == '\\' && p[1]) { p++; continue; }
        if (!end && cc) { if (*p == ']') cc = 0; continue; }
        if (!end && *p == '[') { cc = 1; continue; }
        if (!end && *p == '(') { depth++; continue; }
        if (!end && *p == ')') { if (depth > 0) depth--; continue; }
        if (end || (*p == '|' && depth == 0)) {
            char lit[256];
            size_t ll = mp_branch_lit(bstart, (size_t)(p - bstart), lit, sizeof(lit));
            if (ll < 6 || mp->nent + 4 >= 2048) {
                mp->always[w] |= bit;
            } else {
                uint8_t clen = ll > 28 ? 28 : (uint8_t)ll;
                for (uint8_t off = 0; off < 4; off++) {
                    uint32_t h = mp_hash3((uint8_t)lit[off], (uint8_t)lit[off + 1], (uint8_t)lit[off + 2]);
                    uint16_t id = (uint16_t)(++mp->nent);
                    pg_mp_ent *e = &mp->ent[id];
                    e->pat = (uint16_t)idx;
                    e->off = off;
                    e->len = clen;
                    memcpy(e->lit, lit, clen);
                    e->next = mp->head[h];
                    mp->head[h] = id;
                }
            }
            if (end) break;
            bstart = p + 1;
        }
    }
}
void pg_mp_scan(const pg_mp *mp, const char *s, size_t n, uint64_t out[2]) {
    uint64_t hit[2] = {mp->always[0], mp->always[1]};
    const unsigned char *u = (const unsigned char *)s;
    const uint8_t *low = pg_low_tbl;
    const uint16_t *head = mp->head;
    const pg_mp_ent *ent = mp->ent;
    for (size_t i = 0; i + 3 <= n; i += 4) {
        uint32_t h = mp_hash3(low[u[i]], low[u[i + 1]], low[u[i + 2]]);
        uint16_t id = head[h];
        if (!id) continue;
        do {
            const pg_mp_ent *e = &ent[id];
            id = e->next;
            uint16_t p = e->pat;
            uint64_t bit = 1ull << (p & 63);
            if (hit[p >> 6] & bit) continue;
            if (i < e->off) continue;
            size_t start = i - e->off;
            if (start + e->len > n) continue;
            int eq = 1;
            for (uint8_t k = 0; k < e->len; k++) {
                if (low[u[start + k]] != (uint8_t)e->lit[k]) { eq = 0; break; }
            }
            if (eq) hit[p >> 6] |= bit;
        } while (id);
    }
    out[0] = hit[0];
    out[1] = hit[1];
}
void pg_doc_scan(J *j) {
    static pg_mp doc_mp;
    if (!doc_mp.ready) {
        for (int k = 0; pg_tbl_errors[k].code && k < 66; k++)
            pg_mp_add(&doc_mp, k, pg_tbl_errors[k].pattern);
        for (int k = 0; pg_tbl_sections[k] && k < 16; k++)
            pg_mp_add(&doc_mp, 66 + k, pg_tbl_sections[k]);
        for (int c = 0; pg_tbl_coverage[c].category && c < 18; c++)
            pg_mp_add(&doc_mp, 82 + c, pg_tbl_coverage[c].heading);
        pg_mp_add(&doc_mp, PG_F_IRC, "Point Number:|Reaction path|FORWARD path|Energies reported relative to");
        pg_mp_add(&doc_mp, PG_F_INTERNAL, "Initial Parameters");
        pg_mp_add(&doc_mp, PG_F_GIC, "Initializing the GIC");
        pg_mp_add(&doc_mp, PG_F_OPT, "Optimization ");
        pg_mp_add(&doc_mp, PG_F_STAB, "stable|instabilit");
        pg_mp_add(&doc_mp, PG_F_S2, "S**2 before annihilation");
        pg_mp_add(&doc_mp, PG_F_MO_COEF, "Molecular Orbital Coefficients:");
        pg_mp_add(&doc_mp, PG_F_AO_BASIS, "AO basis set in the form");
        pg_mp_add(&doc_mp, PG_F_EXCITED, "Excited State|E(TD-HF/TD-DFT)|Saving Alpha spin NTOs|Ground to excited|Natural Transition Orbital");
        pg_mp_add(&doc_mp, PG_F_BONDS, "Wiberg bond index|MO bond order|overlap-weighted NAO bond order");
        pg_mp_add(&doc_mp, PG_F_HESSIAN, "Force constants in Cartesian");
        pg_mp_add(&doc_mp, PG_F_RESPONSE, "Polarizability|HyperPolar|polarizability");
        pg_mp_add(&doc_mp, PG_F_NMR, "Isotropic");
        pg_mp_add(&doc_mp, PG_F_SOLVENT, "Solvent|dispersion energy|cavitation energy|repulsion energy");
        pg_mp_add(&doc_mp, PG_F_DIEL, "Dielectric-Dependent Hybrid|Static Dielectric Function");
        pg_mp_add(&doc_mp, PG_F_BOYS, "Foster-Boys Orbital Localization:");
        pg_mp_add(&doc_mp, PG_F_FREQ, "Frequencies");
        pg_mp_add(&doc_mp, PG_F_THERMO, "Zero-point|Thermal correction|Sum of electronic|Kelvin.|Rotational symmetry|E (Thermal)");
        pg_mp_add(&doc_mp, PG_F_ISOTOPES, "Isotopes and Nuclear Properties:");
        pg_mp_add(&doc_mp, PG_F_LARGEST_MO, "largest alpha mo coefficient is");
        pg_mp_add(&doc_mp, PG_F_ENTERING_LINK, "Entering Link");
        pg_mp_add(&doc_mp, PG_F_SCF_FAIL, "Convergence criterion not met|Convergence failure|SCF has not converged|SCF not converged");
        pg_mp_add(&doc_mp, PG_F_ERR_TERM, "error termination");
        doc_mp.ready = 1;
    }
    uint64_t hit[2] = {doc_mp.always[0], doc_mp.always[1]};
    const unsigned char *u = (const unsigned char *)j->s;
    const size_t n = j->n;
    const uint8_t *low = pg_low_tbl;
    const uint16_t *head = doc_mp.head;
    const pg_mp_ent *ent = doc_mp.ent;
    for (size_t i = 0; i + 3 <= n; i += 4) {
        uint32_t h = mp_hash3(low[u[i]], low[u[i + 1]], low[u[i + 2]]);
        uint16_t id = head[h];
        if (!id) continue;
        do {
            const pg_mp_ent *e = &ent[id];
            id = e->next;
            uint16_t p = e->pat;
            int is_sec = (p >= 66 && p < 82);
            uint64_t bit = 1ull << (p & 63);
            if (!is_sec && (hit[p >> 6] & bit)) continue;
            if (i < e->off) continue;
            size_t start = i - e->off;
            if (start + e->len > n) continue;
            int eq = 1;
            for (uint8_t k = 0; k < e->len; k++) {
                if (low[u[start + k]] != (uint8_t)e->lit[k]) { eq = 0; break; }
            }
            if (!eq) continue;
            if (is_sec) {
                /* Verify full section literal when longer than 28 bytes (e.g. "Convergence criterion not met") */
                const char *full = pg_tbl_sections[p - 66];
                size_t flen = strlen(full);
                if (flen > e->len) {
                    if (start + flen > n) continue;
                    int feq = 1;
                    for (size_t k = e->len; k < flen; k++) {
                        if (low[u[start + k]] != low[(unsigned char)full[k]]) { feq = 0; break; }
                    }
                    if (!feq) continue;
                }
                if (j->sec_n == j->sec_cap) {
                    j->sec_cap = j->sec_cap * 2 + 64;
                    j->sec_v = pg_trealloc(j->sec_v, j->sec_cap * sizeof(size_t));
                }
                j->sec_v[j->sec_n++] = start;
            }
            hit[p >> 6] |= bit;
        } while (id);
    }
    j->has[0] = hit[0];
    j->has[1] = hit[1];
    j->has_ready = 1;
}
int pg_isearch(const J *j, const char *pattern) { return branches(pattern, has_one, (void *)j); }

pg_val *pg_read_route(J *j) {
    char *r = pg_alloc(j->a, j->n + 1), *q = r;
    for (size_t i = 0; i < j->t.nl; i++) {
        pg_span l = pg_strip(pg_line(&j->t, i).s, pg_line(&j->t, i).n);
        if (!l.n || *l.s != '#') continue;
        for (size_t k = i; k < j->t.nl; k++) {
            pg_span raw = pg_line(&j->t, k), s = pg_strip(raw.s, raw.n);
            if (pg_starts(s, "---")) break;
            if (raw.n && *raw.s == ' ') raw.s++, raw.n--;
            memcpy(q, raw.s, raw.n); q += raw.n;
        }
        break;
    }
    return STRV(pg_collapse(j->a, r, (size_t)(q - r)));
}
static pg_val *links(J *j) {
    pg_val *out = ARR(), *zero = OBJ(), *commands = OBJ();
    const char *cut = pg_memfind(j->s, j->n, "\n #");
    size_t head = cut ? (size_t)(cut - j->s) : j->n;
    pg_match m;
    EACH(RXM("^[ \\t]*(%[A-Za-z0-9]+)(?:[ \\t]*=[ \\t]*|[ \\t]+|(?=[ \\t]*$))(.*)$"), 0, head)
        SET(commands, pg_dup(j->a, j->s + m.b[1], m.e[1] - m.b[1]), capstrip(j, &m, 2));
    ADD(zero, "index", INTV(0));
    ADD(zero, "commands", commands);
    PUSH(out, zero);
    struct { long link; pg_val *program; long pid; } *ent = NULL;
    size_t ne = 0, cap = 0;
    if (pg_has(j, PG_F_ENTERING_LINK) && pg_contains(j->s, j->n, "Entering Link"))
    EACH(RX("Entering Link\\s+(\\d+)\\s*=\\s*(\\S+)\\s+PID=\\s*(\\d+)"), 0, j->n) {
        if (ne == cap) { cap = cap * 2 + 8; ent = pg_trealloc(ent, cap * sizeof(*ent)); }
        ent[ne].link = capi(j, &m, 1); ent[ne].program = caps(j, &m, 2); ent[ne].pid = capi(j, &m, 3); ne++;
    }
    for (const char *lp = j->s, *le = j->s + j->n; (lp = pg_memfind(lp, (size_t)(le - lp), " Leave Link")); lp += 11) {
        if (lp > j->s && lp[-1] != '\n') continue;
        const char *nl = memchr(lp, '\n', (size_t)(le - lp));
        size_t lend = nl ? (size_t)(nl - j->s) : j->n;
        if (!pg_re_search(RXM("^ Leave Link\\s+(\\d+) at (.+?), MaxMem=\\s*(\\d+)\\s+cpu:\\s*(" NUM ")\\s+elap:\\s*(" NUM ")"), j->s, lend, (size_t)(lp - j->s), &m)) continue;
        long index = capi(j, &m, 1);
        pg_val *program = NULL;
        long pid = 0;
        for (size_t k = 0; k < ne; k++) if (ent[k].link == index) { program = ent[k].program; pid = ent[k].pid; }
        pg_val *o = OBJ();
        ADD(o, "index", INTV(index));
        ADD(o, "line", INTV(lineno(j, m.b[0])));
        ADD(o, "program", program ? program : NUL());
        ADD(o, "process", program ? INTV(pid) : NUL());
        ADD(o, "finished", capstrip(j, &m, 2));
        ADD(o, "memory_limit", INTV(capi(j, &m, 3)));
        ADD(o, "cpu_time", NUMV(capf(j, &m, 4)));
        ADD(o, "wall_time", NUMV(capf(j, &m, 5)));
        PUSH(out, o);
    }
    pg_tfree(ent);
    return out;
}
const char *pg_warning_code(pg_arena *a, const char *text, const char *program) {
    char *t = pg_collapse(a, text, strlen(text));
    char *low = pg_dup(a, t, strlen(t));
    pg_lower(low);
    size_t n = strlen(t);
    pg_match m;
    if (pg_re_at(pg_rx("^[*\\s]*warning\\W*", 0), low, n, 0, &m)) { t += m.e[0]; low += m.e[0]; n -= m.e[0]; }
    const pg_codepat *rules = !strcmp(program, "gaussian") ? pg_tbl_warn_gaussian
                              : !strcmp(program, "runflow") ? pg_tbl_warn_runflow : NULL;
    for (; rules && rules->code; rules++) {
        J j = {.a = a, .s = low, .n = n};
        if (pg_isearch(&j, rules->pattern)) return pg_fmt(a, "%s.warning.%s", program, rules->code);
    }
    char *c = pg_collapse(a, low, n);
    size_t len = strlen(c);
    char *masked = pg_alloc(a, 2 * len + 1), *q = masked;
    for (const char *p = c, *e = c + len; p < e;) {
        size_t k = pg_numlen(p, e);
        if (k) { *q++ = '#'; p += k; } else *q++ = *p++;
    }
    char hex[65];
    pg_sha256(masked, (size_t)(q - masked), hex);
    hex[12] = 0;
    return pg_fmt(a, "%s.warning.other-%s", program, hex);
}
static void warnings(J *j, pg_val *list, pg_val *codes) {
    offs at = {0};
    pg_ifind_all(&at, j->s, j->n, "warn");
    size_t done = (size_t)-1;
    for (size_t k = 0; k < at.n; k++) {
        size_t p = at.v[k], e = p + 4;
        if (p && (pg_re_has("^\\w", 0, j->s + p - 1, 1))) continue;
        if (e + 3 <= j->n && !strncasecmp(j->s + e, "ing", 3)) e += 3;
        if (e < j->n && pg_re_has("^\\w", 0, j->s + e, 1)) continue;
        size_t i = lineno(j, p) - 1;
        if (i == done) continue;
        done = i;
        pg_span line = pg_line(&j->t, i);
        if (pg_contains(line.s, line.n, "may not be used")) continue;
        char *buf = NULL;
        size_t len = 0, cap = 0, indent = 0;
        while (indent < line.n && (line.s[indent] == ' ' || line.s[indent] == '\t')) indent++;
        for (size_t c = i; c < j->t.nl; c++) {
            pg_span l = pg_line(&j->t, c), s = pg_strip(l.s, l.n);
            if (c > i) {
                size_t d = 0;
                while (d < l.n && (l.s[d] == ' ' || l.s[d] == '\t')) d++;
                if (!s.n || d <= indent) break;
            }
            if (len + s.n + 2 > cap) { cap = (len + s.n + 2) * 2; buf = pg_trealloc(buf, cap); }
            if (c > i) buf[len++] = ' ';
            memcpy(buf + len, s.s, s.n);
            len += s.n;
        }
        const char *msg = pg_dup(j->a, buf, len);
        pg_tfree(buf);
        PUSH(list, STRV(msg));
        PUSH(codes, STRV(pg_warning_code(j->a, msg, "gaussian")));
    }
    pg_tfree(at.v);
}
static pg_val *diagnostic(J *j, size_t i, const char *code) {
    pg_span s = pg_strip(pg_line(&j->t, i).s, pg_line(&j->t, i).n);
    const char *p = s.s, *e = s.s + s.n;
    int dashes = 0;
    while (dashes < 2 && p < e) {
        if (*p == '-') p++;
        else if (p + 3 <= e && (!memcmp(p, "\xe2\x80\x93", 3) || !memcmp(p, "\xe2\x80\x94", 3))) p += 3;
        else break;
        dashes++;
    }
    if (dashes && p < e && (*p == ' ' || *p == '\t')) while (p < e && (*p == ' ' || *p == '\t')) p++;
    else p = s.s;
    char *msg = pg_alloc(j->a, (size_t)(e - p) + 1), *q = msg;
    while (p < e) {
        if ((*p == ' ' || *p == '\t') && p + 1 < e && (p[1] == ' ' || p[1] == '\t')) {
            while (p < e && (*p == ' ' || *p == '\t')) p++;
            *q++ = ' ';
        } else *q++ = *p++;
    }
    pg_val *o = OBJ();
    ADD(o, "code", STRV(code));
    ADD(o, "line", INTV(i + 1));
    ADD(o, "message", STRV(msg));
    return o;
}
static int ends(const char *s, const char *tail) {
    size_t n = strlen(s), m = strlen(tail);
    return n >= m && !strcmp(s + n - m, tail);
}
static void errors_of(J *j, pg_val *job) {
    if (j->has_ready) {
        uint64_t em0 = j->has[0], em1 = j->has[1] & 3ull;
        if (!(em0 | em1) && !pg_has(j, PG_F_ERR_TERM)) {
            SET(job, "errors", ARR());
            SET(job, "error_context", ARR());
            return;
        }
    }
    size_t nl = j->t.nl;
    int *code = pg_tmalloc((nl + 1) * sizeof(int));
    for (size_t i = 0; i <= nl; i++) code[i] = -1;
    /* Filter out ~98% of routine/numeric lines in one pass so the error catalogue only scans candidate lines. */
    size_t ccap = j->n / 8 + 4096, clen = 0, ncand = 0, lcap = nl / 8 + 64;
    char *cbuf = pg_tmalloc(ccap);
    size_t *clmap = pg_tmalloc(lcap * sizeof(size_t));
    for (size_t i = 0; i < nl; i++) {
        pg_span l = pg_line(&j->t, i);
        const char *p = l.s, *e = l.s + l.n;
        while (p < e && (*p == ' ' || *p == '\t')) p++;
        size_t rem = (size_t)(e - p);
        if (rem < 6) continue;
        unsigned char c0 = (unsigned char)p[0];
        if ((c0 >= '0' && c0 <= '9') || c0 == '-' || c0 == '+' || c0 == '.') continue;
        if ((c0 == 'A' && rem >= 6 && (!memcmp(p, "Alpha ", 6) || !memcmp(p, "Atom  ", 6)))
            || (c0 == 'B' && rem >= 5 && !memcmp(p, "Beta ", 5))
            || (c0 == 'C' && rem >= 6 && !memcmp(p, "Cycle ", 6))
            || (c0 == 'D' && rem >= 5 && !memcmp(p, "DIIS:", 5))
            || (c0 == 'E' && rem >= 2 && (p[1] == '=' || (rem >= 15 && !memcmp(p, "Eigenvalues ---", 15))))
            || (c0 == 'F' && rem >= 11 && (!memcmp(p, "Frequencies", 11) || !memcmp(p, "Frc consts ", 11)))
            || (c0 == 'G' && rem >= 8 && !memcmp(p, "GradGrad", 8))
            || (c0 == 'I' && rem >= 9 && !memcmp(p, "IR Inten ", 9))
            || (c0 == 'L' && rem >= 10 && !memcmp(p, "Leave Link", 10))
            || (c0 == 'M' && rem >= 13 && (!memcmp(p, "Maximum Force", 13) || !memcmp(p, "Maximum Displ", 13)))
            || (c0 == 'R' && rem >= 6 && (!memcmp(p, "RMSDP=", 6) || !memcmp(p, "RMS   ", 6) || !memcmp(p, "Red. m", 6)))
            || (c0 == 'S' && rem >= 9 && !memcmp(p, "SCF Done:", 9)))
            continue;
        if (clen + rem + 2 > ccap) { ccap = (clen + rem + 2) * 2; cbuf = pg_trealloc(cbuf, ccap); }
        if (ncand + 1 >= lcap) { lcap *= 2; clmap = pg_trealloc(clmap, lcap * sizeof(size_t)); }
        memcpy(cbuf + clen, p, rem);
        cbuf[clen + rem] = '\n';
        clen += rem + 1;
        clmap[ncand++] = i;
    }
    cbuf[clen] = 0;
    if (ncand) {
        static pg_mp err_mp;
        if (!err_mp.ready) {
            for (int k = 0; pg_tbl_errors[k].code; k++) pg_mp_add(&err_mp, k, pg_tbl_errors[k].pattern);
            err_mp.ready = 1;
        }
        uint64_t mask[2] = {0, 0};
        pg_mp_scan(&err_mp, cbuf, clen, mask);
        if (mask[0] | mask[1]) {
            J cj = {.a = j->a, .s = cbuf, .n = clen, .t = pg_index(pg_tmp(), cbuf, clen)};
            for (int k = 0; pg_tbl_errors[k].code; k++) {
                if (!(mask[k >> 6] & (1ull << (k & 63)))) continue;
                offs at = {0};
                pg_isearch_all(&at, &cj, pg_tbl_errors[k].pattern);
                for (size_t q = 0; q < at.n; q++) {
                    size_t ci = pg_lineno(&cj.t, at.v[q]) - 1;
                    if (ci < ncand) { size_t orig = clmap[ci]; if (code[orig] < 0) code[orig] = k; }
                }
                pg_tfree(at.v);
            }
        }
    }
    pg_tfree(cbuf); pg_tfree(clmap);
    offs term = {0};
    pg_ifind_all(&term, j->s, j->n, "error termination");
    pg_val *errors = ARR(), *context = ARR();
    char *is_error = pg_tzalloc(nl + 1, 1), *in_context = pg_tzalloc(nl + 1, 1);
    size_t *order = pg_tmalloc((nl + 1) * sizeof(size_t)), norder = 0;
    for (size_t i = 0; i < nl; i++)
        if (code[i] >= 0) { PUSH(errors, diagnostic(j, i, pg_fmt(j->a, "gaussian.error.%s", pg_tbl_errors[code[i]].code))); is_error[i] = 1; }
    size_t last = (size_t)-1;
    for (size_t q = 0; q < term.n; q++) {
        size_t i = lineno(j, term.v[q]) - 1;
        if (i == last) continue;
        last = i;
        for (size_t p = i >= 6 ? i - 6 : 0; p < i; p++) {
            pg_span s = pg_strip(pg_line(&j->t, p).s, pg_line(&j->t, p).n);
            size_t c = 0;
            while (c < s.n && strchr("-*= ", s.s[c])) c++;
            if (s.n && c < s.n && !in_context[p]) { in_context[p] = 1; order[norder++] = p; }
        }
    }
    int steps = 0, other = 0;
    for (uint32_t i = 0; i < errors->n; i++)
        steps |= !strncmp(pg_s(pg_get(errors->u.a[i], "message")), "Number of steps exceeded", 24);
    if (steps) {
        pg_val *kept = ARR();
        for (uint32_t i = 0; i < errors->n; i++)
            if (!ends(pg_s(pg_get(errors->u.a[i], "code")), "optimization-stopped")) PUSH(kept, errors->u.a[i]);
        errors = kept;
    }
    for (uint32_t i = 0; i < errors->n; i++) other |= !ends(pg_s(pg_get(errors->u.a[i], "code")), "termination");
    if (other) {
        pg_val *kept = ARR();
        for (uint32_t i = 0; i < errors->n; i++)
            if (!ends(pg_s(pg_get(errors->u.a[i], "code")), "termination")) PUSH(kept, errors->u.a[i]);
        errors = kept;
    }
    for (size_t q = 0; q < norder; q++)
        if (!is_error[order[q]]) PUSH(context, diagnostic(j, order[q], "gaussian.error.termination-context"));
    SET(job, "errors", errors);
    SET(job, "error_context", context);
    pg_tfree(code); pg_tfree(term.v); pg_tfree(is_error); pg_tfree(in_context); pg_tfree(order);
}
void pg_read_settings(J *j, pg_val *job, const char *route) {
    pg_match m, basis, indep, electrons, method, core, overlap, coef, rot, rep, exch, charge, atoms, version, cpus, group, mass;
    int hb = last_lit("NBasis=", RX("NBasis=\\s*(\\d+)"), j, &basis);
    int hi = last_lit("NBsUse=", RX("NBsUse=\\s*(\\d+)"), j, &indep);
    int he = last_lit("alpha electrons", RX("(\\d+) alpha electrons\\s+(\\d+) beta electrons"), j, &electrons);
    int hm = last_lit("SCF Done:", RX("SCF Done:\\s+E\\(([^)]+)\\)"), j, &method);
    pg_val *closed = NUL();
    if (he) {
        if (electrons.e[1] - electrons.b[1] != electrons.e[2] - electrons.b[2] ||
            memcmp(j->s + electrons.b[1], j->s + electrons.b[2], electrons.e[1] - electrons.b[1])) closed = BOOLV(0);
        else if (hm) {
            const char *u = j->s + method.b[1];
            char c0 = (char)(u[0] & ~32), c1 = method.e[1] - method.b[1] > 1 ? (char)(u[1] & ~32) : 0;
            if (c0 == 'R' && c1 == 'O') closed = BOOLV(0);
            else if (c0 == 'R') closed = BOOLV(1);
        }
    }
    int hco = last_lit("NFC=", RX("NFC=\\s*(\\d+)"), j, &core);
    int hov = last_lit("EigKep=", RX("EigKep=\\s*(" NUM ")"), j, &overlap);
    offs at = {0};
    if (pg_has(j, PG_F_LARGEST_MO)) pg_ifind_all(&at, j->s, j->n, "largest alpha mo coefficient is");
    int hcf = 0;
    for (size_t k = 0; k < at.n; k++)
        if (pg_re_at(pg_rx("largest alpha mo coefficient is\\s+(" NUM ")", PG_RE_I), j->s, j->n, at.v[k], &coef)) hcf = 1;
    pg_match coefm = {0};
    for (size_t k = at.n; k-- > 0;)
        if (pg_re_at(pg_rx("largest alpha mo coefficient is\\s+(" NUM ")", PG_RE_I), j->s, j->n, at.v[k], &coefm)) break;
    pg_tfree(at.v);
    int hro = last_lit("Rotational constants (GHZ):", RX("Rotational constants \\(GHZ\\):([^\\n]+)"), j, &rot);
    int hre = last_lit("nuclear repulsion energy", RX("nuclear repulsion energy\\s+(" NUM ")"), j, &rep);
    int hex = last_lit("ScaHFX=", RX("ScaHFX=\\s*(" NUM ")"), j, &exch);
    int hch = last_lit("Multiplicity", RX("Charge\\s*=\\s*(-?\\d+)\\s+Multiplicity\\s*=\\s*(\\d+)"), j, &charge);
    int hat = last_lit("NAtoms=", RX("NAtoms=\\s*(\\d+)"), j, &atoms);
    int hve = last_lit("Gaussian ", RX("Gaussian\\s+\\d+:\\s*([^\\n]+)"), j, &version);
    int hcp = last_lit("Will use up to", RX("Will use up to\\s+(\\d+) processors"), j, &cpus);
    int hpg = last_lit("Full point group", RX("Full point group\\s+(\\S+)"), j, &group);
    int hms = last_lit("Molecular mass:", RX("Molecular mass:\\s*(" NUM ")"), j, &mass);

    pg_val *masses = ARR();
    {
        offs tables = {0};
        if (pg_has(j, PG_F_ISOTOPES)) pg_find_all(&tables, j->s, j->n, "Isotopes and Nuclear Properties:");
        for (size_t k = 0; k < tables.n; k++) {
            size_t b = tables.v[k] + strlen("Isotopes and Nuclear Properties:");
            size_t e = k + 1 < tables.n ? tables.v[k + 1] : j->n;
            const char *leave = pg_memfind(j->s + b, e - b, "Leave Link");
            if (leave) e = (size_t)(leave - j->s);
            pg_val *values = ARR();
            EACH(RX("AtmWgt=([^\\n]*)"), b, e) {
                pg_val *v = pg_numvec(j->a, j->s + m.b[1], m.e[1] - m.b[1]);
                for (uint32_t q = 0; q < v->n; q++) PUSH(values, NUMV(v->u.f[q]));
            }
            if (values->n) masses = values;
        }
        pg_tfree(tables.v);
    }
    pg_val *timing = OBJ();
    for (int k = 0; k < 2; k++) {
        const pg_re *r = k ? RX("Elapsed time:\\s*(\\d+) days\\s*(\\d+) hours\\s*(\\d+) minutes\\s*(" NUM ") seconds")
                           : RX("Job cpu time:\\s*(\\d+) days\\s*(\\d+) hours\\s*(\\d+) minutes\\s*(" NUM ") seconds");
        if (last_lit(k ? "Elapsed time:" : "Job cpu time:", r, j, &m))
            SET(timing, k ? "wall_time" : "cpu_time",
                NUMV(86400.0 * capi(j, &m, 1) + 3600.0 * capi(j, &m, 2) + 60.0 * capi(j, &m, 3) + capf(j, &m, 4)));
    }
    ADD(job, "version", hve ? capstrip(j, &version, 1) : NUL());
    ADD(job, "processors", hcp ? INTV(capi(j, &cpus, 1)) : NUL());
    ADD(job, "links", links(j));
    ADD(job, "point_group", hpg ? caps(j, &group, 1) : NUL());
    ADD(job, "molecular_mass", hms ? NUMV(capf(j, &mass, 1)) : NUL());
    ADD(job, "atomic_masses", masses);
    ADD(job, "timing", timing);
    errors_of(j, job);
    ADD(job, "charge", hch ? INTV(capi(j, &charge, 1)) : NUL());
    ADD(job, "multiplicity", hch ? INTV(capi(j, &charge, 2)) : NUL());
    ADD(job, "atom_count", hat ? INTV(capi(j, &atoms, 1)) : NUL());
    ADD(job, "request", pg_request(j->a, route));
    ADD(job, "route", STRV(route));
    ADD(job, "normal_termination", BOOLV(pg_contains(j->s, j->n, "Normal termination of Gaussian")));
    ADD(job, "error_termination", BOOLV(pg_contains(j->s, j->n, "Error termination")));
    pg_val *warn = ARR(), *codes = ARR();
    warnings(j, warn, codes);
    ADD(job, "warnings", warn);
    ADD(job, "warning_codes", codes);
    ADD(job, "basis_count", hb ? INTV(capi(j, &basis, 1)) : NUL());
    ADD(job, "independent_count", hi ? INTV(capi(j, &indep, 1)) : NUL());
    pg_val *ec = NUL();
    if (he) { ec = ARR(); PUSH(ec, INTV(capi(j, &electrons, 1))); PUSH(ec, INTV(capi(j, &electrons, 2))); }
    ADD(job, "electron_counts", ec);
    ADD(job, "closed_shell", closed);
    ADD(job, "overlap_minimum", hov ? NUMV(capf(j, &overlap, 1)) : NUL());
    ADD(job, "coefficient_maximum", hcf ? NUMV(pg_pf(j->s + coefm.b[1], coefm.e[1] - coefm.b[1])) : NUL());
    ADD(job, "frozen_core", hco ? INTV(capi(j, &core, 1)) : NUL());
    ADD(job, "exact_exchange", hex ? NUMV(capf(j, &exch, 1)) : NUL());
    pg_val *rc = ARR();
    if (hro) {
        pg_span w[16];
        int nw = pg_words(j->s + rot.b[1], rot.e[1] - rot.b[1], w, 16);
        for (int k = 0; k < nw && k < 16; k++)
            PUSH(rc, pg_isnum(w[k].s, w[k].n) ? NUMV(pg_pf(w[k].s, w[k].n)) : NUL());
    }
    ADD(job, "rotational_constants", rc);
    ADD(job, "nuclear_repulsion", hre ? NUMV(capf(j, &rep, 1)) : NUL());
    ADD(job, "optimization_complete", BOOLV(pg_contains(j->s, j->n, "Optimization completed")));
}

