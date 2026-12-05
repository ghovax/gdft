#include "re.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define pool pg_re_pool
#define nn pg_re_node
#define firstset pg_re_firstset
#define emit pg_re_emit
node *pg_re_node(pg_re *r, int t, node *next) { node *n = pool(r, sizeof(*n)); n->t = t; n->next = next; return n; }

/* first bytes a path from n can consume; returns 0 when it may succeed without consuming or is unknown */
int pg_re_firstset(const node *n, cset *s, int depth) {
    while (n && depth < 64) {
        switch (n->t) {
        case N_SET: for (int i = 0; i < 32; i++) s->b[i] |= n->set.b[i]; return 1;
        case N_STR: add(s, n->str[0]); return 1;
        case N_SAVE: case N_BOL: case N_SOS: case N_WB: case N_NWB: case N_LOOK: n = n->next; break;
        case N_STAR1:
            for (int i = 0; i < 32; i++) s->b[i] |= n->set.b[i];
            if (n->min > 0) return 1;
            n = n->next; break;
        case N_ALT:
            for (int b = 0; b < n->nb; b++) if (!firstset(n->br[b], s, depth + 1)) return 0;
            return 1;
        case N_REP:
            if (!firstset(n->body, s, depth + 1)) return 0;
            if (n->min > 0) return 1;
            n = n->next; break;
        default: return 0;
        }
        depth++;
    }
    return 0;
}
static int width(const ast *a) {
    int w = 0;
    switch (a->t) {
    case A_LIT: case A_SET: return 1;
    case A_SEQ: for (int i = 0; i < a->nk; i++) { int x = width(a->k[i]); if (x < 0) return -1; w += x; } return w;
    case A_ALT: w = width(a->k[0]); for (int i = 1; i < a->nk; i++) if (width(a->k[i]) != w) return -1; return w;
    case A_GRP: return width(a->k[0]);
    case A_REP: w = width(a->k[0]); return a->min == a->max && w >= 0 ? w * a->min : -1;
    case A_BREF: return -1;
    default: return 0;
    }
}
node *pg_re_emit(pg_re *r, const ast *a, node *next) {
    node *n;
    switch (a->t) {
    case A_SEQ: {
        for (int i = a->nk - 1; i >= 0;) {
            if (a->k[i]->t == A_LIT) {
                int j = i;
                while (j >= 0 && a->k[j]->t == A_LIT) j--;
                int len = i - j;
                unsigned char *s = pool(r, (size_t)len);
                for (int k = 0; k < len; k++) s[k] = a->k[j + 1 + k]->c;
                n = nn(r, N_STR, next);
                n->str = s; n->len = len;
                next = n;
                i = j;
            } else next = emit(r, a->k[i--], next);
        }
        return next;
    }
    case A_LIT: {
        unsigned char *s = pool(r, 1);
        s[0] = a->c;
        n = nn(r, N_STR, next); n->str = s; n->len = 1;
        return n;
    }
    case A_SET: n = nn(r, N_SET, next); n->set = a->set; return n;
    case A_BOL: return nn(r, N_BOL, next);
    case A_EOL: return nn(r, N_EOL, next);
    case A_SOS: return nn(r, N_SOS, next);
    case A_EOS: return nn(r, N_EOS, next);
    case A_WB: return nn(r, N_WB, next);
    case A_NWB: return nn(r, N_NWB, next);
    case A_BREF: n = nn(r, N_BREF, next); n->id = a->grp; return n;
    case A_GRP: {
        node *close = nn(r, N_SAVE, next);
        close->id = 2 * a->grp + 1;
        n = nn(r, N_SAVE, emit(r, a->k[0], close));
        n->id = 2 * a->grp;
        return n;
    }
    case A_LOOK:
        n = nn(r, N_LOOK, next);
        n->neg = a->neg; n->behind = a->behind;
        n->width = a->behind ? width(a->k[0]) : 0;
        n->body = emit(r, a->k[0], nn(r, N_OK, NULL));
        return n;
    case A_ALT: {
        n = nn(r, N_ALT, next);
        n->nb = a->nk;
        n->br = pool(r, (size_t)a->nk * sizeof(node *));
        n->brfirst = pool(r, (size_t)a->nk * sizeof(cset));
        for (int i = 0; i < a->nk; i++) {
            n->br[i] = emit(r, a->k[i], next);
            cset s = {{0}};
            if (a->k[i]->t == A_SEQ && a->k[i]->nk == 0) memset(&s, 0xff, sizeof(s));
            else if (!firstset(n->br[i], &s, 0)) memset(&s, 0xff, sizeof(s));
            n->brfirst[i] = s;
        }
        if (n->nb > 12) {
            n->disp = pool(r, 256 * sizeof(*n->disp));
            n->ndisp = pool(r, 256 * sizeof(*n->ndisp));
            size_t total = 0;
            for (int c = 0; c < 256; c++) {
                int k = 0;
                for (int i = 0; i < n->nb; i++) k += has(&n->brfirst[i], (unsigned char)c);
                n->ndisp[c] = (unsigned short)k;
                total += (size_t)(k ? k : 1);
            }
            unsigned short *slab = pool(r, total * sizeof(unsigned short));
            for (int c = 0; c < 256; c++) {
                n->disp[c] = slab;
                int k = 0;
                for (int i = 0; i < n->nb; i++) if (has(&n->brfirst[i], (unsigned char)c)) slab[k++] = (unsigned short)i;
                slab += k ? k : 1;
            }
        }
        return n;
    }
    case A_REP: {
        const ast *k = a->k[0];
        while (k->t == A_SEQ && k->nk == 1) k = k->k[0];
        if (k->t == A_SET || k->t == A_LIT) {
            n = nn(r, N_STAR1, next);
            if (k->t == A_SET) n->set = k->set; else add(&n->set, k->c);
        } else {
            n = nn(r, N_REP, next);
            n->id = r->nrep++;
            node *end = nn(r, N_REPEND, NULL);
            end->body = n;
            n->body = emit(r, k, end);
        }
        n->min = a->min; n->max = a->max < 0 ? INT32_MAX : a->max; n->greedy = a->greedy;
        return n;
    }
    }
    return next;
}

