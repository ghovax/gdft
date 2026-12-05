#include "pgauss/pg_num.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _p10[] = {1e0,  1e1,  1e2,  1e3,  1e4,  1e5,  1e6,  1e7,  1e8,  1e9,  1e10, 1e11,
                              1e12, 1e13, 1e14, 1e15, 1e16, 1e17, 1e18, 1e19, 1e20, 1e21, 1e22};

/* the rare cases the fast paths cannot decide go to strtod on a bounded copy */
static double slow(const char *p, const char *e) {
    char b[128];
    size_t n = (size_t)(e - p);
    if (n >= sizeof(b)) n = sizeof(b) - 1;
    for (size_t i = 0; i < n; i++) b[i] = p[i] == 'D' ? 'E' : p[i] == 'd' ? 'e' : p[i];
    b[n] = 0;
    return strtod(b, NULL);
}
/* m * 10^e for a magnitude outside the exact range: carried in double-double and rounded when unambiguous */
static int scaled(uint64_t m, int e, double *out) {
    if (e < -280 || e > 280) return 0;
    double hi = (double)m, lo = (double)(int64_t)(m - (uint64_t)hi);
    int k = e < 0 ? -e : e;
    while (k) {
        const int step = k > 22 ? 22 : k;
        const double p = _p10[step];
        if (e > 0) {
            const double h = hi * p, l = fma(hi, p, -h) + lo * p;
            hi = h + l;
            lo = l - (hi - h);
        } else {
            const double q = hi / p, r = fma(-q, p, hi) + lo, l = r / p;
            hi = q + l;
            lo = l - (hi - q);
        }
        k -= step;
    }
    /* the error stays far below 2^-96 relative; refuse near the halfway points */
    const double ulp = nextafter(fabs(hi), INFINITY) - fabs(hi);
    if (fabs(fabs(lo) - 0.5 * ulp) <= fabs(hi) * 0x1p-92) return 0;
    if (fabs(fabs(lo) - 0.25 * ulp) <= fabs(hi) * 0x1p-92) return 0;
    *out = hi;
    return 1;
}
double pg_atod(const char *p, const char *end, const char **next) {
    const char *s = p;
    int neg = 0;
    if (s < end && (*s == '-' || *s == '+')) neg = *s++ == '-';
    uint64_t m = 0;
    int digits = 0, exp = 0, truncated = 0;
    const char *first = s;
    while (s < end && (unsigned)(*s - '0') < 10u) {
        if (digits < 19) { m = 10 * m + (uint64_t)(*s - '0'); digits += m != 0; }
        else { exp++; truncated |= *s != '0'; }
        s++;
    }
    int any = s > first;
    if (s < end && *s == '.') {
        const char *f = ++s;
        while (s < end && (unsigned)(*s - '0') < 10u) {
            if (digits < 19) { m = 10 * m + (uint64_t)(*s - '0'); digits += m != 0; exp--; }
            else truncated |= *s != '0';
            s++;
        }
        any |= s > f;
    }
    if (!any) { if (next) *next = p; return NAN; }
    if (s < end && ((*s | 32) == 'e' || (*s | 32) == 'd')) {
        const char *q = s + 1;
        int eneg = 0, e = 0;
        if (q < end && (*q == '-' || *q == '+')) eneg = *q++ == '-';
        if (q < end && (unsigned)(*q - '0') < 10u) {
            while (q < end && (unsigned)(*q - '0') < 10u) { if (e < 100000) e = 10 * e + (*q - '0'); q++; }
            exp += eneg ? -e : e;
            s = q;
        }
    }
    if (next) *next = s;
    double v;
    if (!m) v = 0;
    else if (!truncated && m < (1ull << 53) && exp >= -22 && exp <= 22) v = exp < 0 ? (double)m / _p10[-exp] : (double)m * _p10[exp];
    else if (truncated || !scaled(m, exp, &v)) return slow(p, s);
    return neg ? -v : v;
}
int64_t pg_atoi(const char *p, const char *end, const char **next) {
    const char *s = p;
    int neg = 0;
    if (s < end && (*s == '-' || *s == '+')) neg = *s++ == '-';
    uint64_t m = 0;
    const char *first = s;
    while (s < end && (unsigned)(*s - '0') < 10u) m = 10 * m + (uint64_t)(*s++ - '0');
    if (s == first) { if (next) *next = p; return 0; }
    if (next) *next = s;
    return neg ? -(int64_t)m : (int64_t)m;
}
