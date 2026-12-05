/* DEFLATE (RFC 1951) decompression into a caller's buffer of known size. */
#include "pgauss/pg_npz.h"
#include <string.h>

typedef struct {
    const unsigned char *in;
    size_t nin, ipos, opos, nout;
    unsigned char *out;
    uint32_t bits;
    int nbits, err;
} st;
static int get(st *s, int n) {
    while (s->nbits < n) {
        if (s->ipos >= s->nin) { s->err = 1; return 0; }
        s->bits |= (uint32_t)s->in[s->ipos++] << s->nbits;
        s->nbits += 8;
    }
    const int v = (int)(s->bits & ((1u << n) - 1));
    s->bits >>= n;
    s->nbits -= n;
    return v;
}
typedef struct { short count[16], symbol[320]; } huff;
static void build(huff *h, const unsigned char *length, int n) {
    short offs[16];
    memset(h->count, 0, sizeof(h->count));
    for (int i = 0; i < n; i++) h->count[length[i]]++;
    h->count[0] = 0;
    offs[1] = 0;
    for (int l = 1; l < 15; l++) offs[l + 1] = (short)(offs[l] + h->count[l]);
    for (int i = 0; i < n; i++) if (length[i]) h->symbol[offs[length[i]]++] = (short)i;
}
static int decode(st *s, const huff *h) {
    int code = 0, first = 0, index = 0;
    for (int l = 1; l <= 15; l++) {
        code |= get(s, 1);
        const int count = h->count[l];
        if (code - count < first) return h->symbol[index + code - first];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
        if (s->err) break;
    }
    s->err = 1;
    return -1;
}
static void codes(st *s, const huff *lit, const huff *dist) {
    static const short base[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
                                   115, 131, 163, 195, 227, 258};
    static const short extra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const unsigned short dbase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513,
                                             769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const short dextra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    for (;;) {
        int sym = decode(s, lit);
        if (s->err || sym == 256) return;
        if (sym < 256) {
            if (s->opos >= s->nout) { s->err = 1; return; }
            s->out[s->opos++] = (unsigned char)sym;
            continue;
        }
        sym -= 257;
        if (sym >= 29) { s->err = 1; return; }
        int len = base[sym] + get(s, extra[sym]);
        const int d = decode(s, dist);
        if (s->err || d >= 30) { s->err = 1; return; }
        const size_t back = dbase[d] + (size_t)get(s, dextra[d]);
        if (back > s->opos || s->opos + (size_t)len > s->nout) { s->err = 1; return; }
        while (len--) { s->out[s->opos] = s->out[s->opos - back]; s->opos++; }
    }
}
int pg_inflate(const unsigned char *in, size_t nin, unsigned char *out, size_t nout) {
    st s = {in, nin, 0, 0, nout, out, 0, 0, 0};
    huff lit, dist;
    int last;
    do {
        last = get(&s, 1);
        const int type = get(&s, 2);
        if (type == 0) {
            s.bits = 0;
            s.nbits = 0;
            if (s.ipos + 4 > nin) return -1;
            const size_t len = in[s.ipos] | (size_t)in[s.ipos + 1] << 8;
            s.ipos += 4;
            if (s.ipos + len > nin || s.opos + len > nout) return -1;
            memcpy(out + s.opos, in + s.ipos, len);
            s.ipos += len;
            s.opos += len;
        } else if (type == 1) {
            unsigned char length[320];
            for (int i = 0; i < 288; i++) length[i] = i < 144 ? 8 : i < 256 ? 9 : i < 280 ? 7 : 8;
            build(&lit, length, 288);
            memset(length, 5, 30);
            build(&dist, length, 30);
            codes(&s, &lit, &dist);
        } else if (type == 2) {
            static const short order[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
            unsigned char length[320] = {0};
            const int nlen = get(&s, 5) + 257, ndist = get(&s, 5) + 1, ncode = get(&s, 4) + 4;
            if (nlen > 286 || ndist > 30) return -1;
            for (int i = 0; i < ncode; i++) length[order[i]] = (unsigned char)get(&s, 3);
            huff code;
            build(&code, length, 19);
            memset(length, 0, sizeof(length));
            for (int i = 0; i < nlen + ndist && !s.err;) {
                const int sym = decode(&s, &code);
                if (s.err) return -1;
                if (sym < 16) { length[i++] = (unsigned char)sym; continue; }
                int value = 0, repeat;
                if (sym == 16) { if (!i) return -1; value = length[i - 1]; repeat = 3 + get(&s, 2); }
                else if (sym == 17) repeat = 3 + get(&s, 3);
                else repeat = 11 + get(&s, 7);
                if (i + repeat > nlen + ndist) return -1;
                while (repeat--) length[i++] = (unsigned char)value;
            }
            build(&lit, length, nlen);
            build(&dist, length + nlen, ndist);
            codes(&s, &lit, &dist);
        } else return -1;
    } while (!last && !s.err);
    return !s.err && s.opos == nout ? 0 : -1;
}
