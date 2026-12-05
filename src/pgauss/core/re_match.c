#include "re.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const unsigned char *s, *e; const unsigned char *cap[2 * PG_RE_MAXG]; int flags; long fuel; 
                 int *cnt; const unsigned char **last; const unsigned char *end; } ctx;
static inline int wordc(unsigned char c) {
    return (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_' || c >= 128;
}
static int run(ctx *x, const node *n, const unsigned char *p);
static int rep_iter(ctx *x, const node *r, const unsigned char *p) {
    int c = x->cnt[r->id];
    const unsigned char *last = x->last[r->id];
    if (c < r->min) {
        x->cnt[r->id] = c + 1; x->last[r->id] = p;
        if (run(x, r->body, p)) return 1;
        x->cnt[r->id] = c; x->last[r->id] = last;
        return 0;
    }
    int more = c < r->max && p != last;
    if (r->greedy && more) {
        x->cnt[r->id] = c + 1; x->last[r->id] = p;
        if (run(x, r->body, p)) return 1;
        x->cnt[r->id] = c; x->last[r->id] = last;
    }
    if (run(x, r->next, p)) return 1;
    x->cnt[r->id] = c;
    if (!r->greedy && more) {
        x->cnt[r->id] = c + 1; x->last[r->id] = p;
        if (run(x, r->body, p)) return 1;
        x->cnt[r->id] = c; x->last[r->id] = last;
    }
    return 0;
}
static int run(ctx *x, const node *n, const unsigned char *p) {
    for (;;) {
        if (--x->fuel < 0) return 0;
        switch (n->t) {
        case N_OK: x->end = p; return 1;
        case N_SET:
            if (p >= x->e || !has(&n->set, *p)) return 0;
            p++; break;
        case N_STR:
            if (x->e - p < n->len || memcmp(p, n->str, (size_t)n->len)) return 0;
            p += n->len; break;
        case N_BOL:
            if (!(p == x->s || ((x->flags & PG_RE_M) && p[-1] == '\n'))) return 0;
            break;
        case N_EOL:
            if (!(p == x->e || (*p == '\n' && ((x->flags & PG_RE_M) || p + 1 == x->e)))) return 0;
            break;
        case N_SOS: if (p != x->s) return 0; break;
        case N_EOS: if (p != x->e) return 0; break;
        case N_WB:
        case N_NWB: {
            int a = p > x->s && wordc(p[-1]), b = p < x->e && wordc(*p);
            if ((a != b) != (n->t == N_WB)) return 0;
            break;
        }
        case N_SAVE: {
            const unsigned char *old = x->cap[n->id];
            x->cap[n->id] = p;
            if (run(x, n->next, p)) return 1;
            x->cap[n->id] = old;
            return 0;
        }
        case N_ALT:
            if (n->disp) {
                if (p >= x->e) { for (int i = 0; i < n->nb; i++) if (run(x, n->br[i], p)) return 1; return 0; }
                const unsigned short *d = n->disp[*p];
                for (int i = 0, m = n->ndisp[*p]; i < m; i++) if (run(x, n->br[d[i]], p)) return 1;
                return 0;
            }
            for (int i = 0; i < n->nb - 1; i++)
                if ((p >= x->e || has(&n->brfirst[i], *p)) && run(x, n->br[i], p)) return 1;
            if (p < x->e && !has(&n->brfirst[n->nb - 1], *p)) return 0;
            n = n->br[n->nb - 1];
            continue;
        case N_STAR1: {
            const unsigned char *q = p;
            if (x->e - p < n->min) return 0;
            for (int i = 0; i < n->min; i++) if (!has(&n->set, *q++)) return 0;
            long extra = (long)n->max - n->min;
            const node *nx = n->next;
            int first = nx->t == N_STR ? nx->str[0] : -1;
            if (n->greedy) {
                const unsigned char *low = q;
                while (q < x->e && extra > 0 && has(&n->set, *q)) q++, extra--;
                for (;; q--) {
                    if (--x->fuel < 0) return 0;
                    if ((first < 0 || (q < x->e && *q == first)) && run(x, nx, q)) return 1;
                    if (q == low) return 0;
                }
            }
            for (;; q++, extra--) {
                if (--x->fuel < 0) return 0;
                if ((first < 0 || (q < x->e && *q == first)) && run(x, nx, q)) return 1;
                if (extra <= 0 || q >= x->e || !has(&n->set, *q)) return 0;
            }
        }
        case N_REP: {
            int c = x->cnt[n->id];
            const unsigned char *l = x->last[n->id];
            x->cnt[n->id] = 0; x->last[n->id] = NULL;
            if (rep_iter(x, n, p)) return 1;
            x->cnt[n->id] = c; x->last[n->id] = l;
            return 0;
        }
        case N_REPEND: return rep_iter(x, n->body, p);
        case N_LOOK: {
            const unsigned char *q = p;
            int ok = 0;
            if (n->behind) { if (n->width >= 0 && p - x->s >= n->width) { q = p - n->width; ok = run(x, n->body, q); } }
            else ok = run(x, n->body, q);
            if (ok == n->neg) return 0;
            break;
        }
        case N_BREF: {
            const unsigned char *b = x->cap[2 * n->id], *e = x->cap[2 * n->id + 1];
            if (!b || !e || x->e - p < e - b || memcmp(p, b, (size_t)(e - b))) return 0;
            p += e - b; break;
        }
        }
        n = n->next;
    }
}
int pg_re_attempt(const pg_re *r, const char *s, size_t n, size_t pos, pg_match *m) {
    ctx x;
    int cnt_s[r->nrep + 1];
    const unsigned char *last_s[r->nrep + 1];
    x.s = (const unsigned char *)s; x.e = x.s + n; x.flags = r->flags; x.fuel = 200000;
    memset(cnt_s, 0, sizeof(cnt_s));
    memset(last_s, 0, sizeof(last_s));
    x.cnt = cnt_s;
    x.last = last_s;
    memset(x.cap, 0, sizeof(x.cap));
    int ok = run(&x, r->start, x.s + pos);
    if (ok && m) {
        m->b[0] = pos; m->e[0] = (size_t)(x.end - x.s);
        for (int g = 1; g < PG_RE_MAXG; g++) {
            const unsigned char *b = x.cap[2 * g], *e = x.cap[2 * g + 1];
            m->b[g] = b && e ? (size_t)(b - x.s) : SIZE_MAX;
            m->e[g] = b && e ? (size_t)(e - x.s) : SIZE_MAX;
        }
    }
    return ok;
}
int pg_re_at(const pg_re *r, const char *s, size_t n, size_t pos, pg_match *m) { return pos <= n && pg_re_attempt(r, s, n, pos, m); }

