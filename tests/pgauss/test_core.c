/* Arenas, value trees, JSON, number reading, text helpers and linear algebra. */
#include "test.h"
#include <stdint.h>
#include <stdlib.h>

static void t_arena(void) {
    static char buffer[1 << 16];
    pg_arena *a = pg_arena_in(buffer, sizeof(buffer));
    ASSERT_TRUE(a != NULL);
    ASSERT_TRUE(pg_arena_in(buffer, 16) == NULL);
    const size_t mark = pg_mark(a);
    char *p = pg_alloc(a, 100);
    ASSERT_EQ((uintptr_t)p % 16, 0);
    ASSERT_EQ(p[99], 0);
    p[0] = 'x';
    char *q = pg_grow(a, p, 100, 4000);
    ASSERT_TRUE(q == p); /* the last block grows in place */
    pg_alloc(a, 1);
    char *r = pg_grow(a, q, 4000, 5000);
    ASSERT_TRUE(r != q);
    ASSERT_EQ(r[0], 'x');
    pg_release(a, mark);
    ASSERT_EQ(pg_arena_used(a), 0);
    ASSERT_STR(pg_fmt(a, "%d-%s", 4, "b"), "4-b");
    pg_arena_free(a); /* a caller's buffer is left alone */

    pg_arena *big = pg_arena_new();
#ifdef __wasm__
    for (int i = 0; i < 32; i++) ASSERT_TRUE(pg_alloc(big, 1 << 20) != NULL);
#else
    for (int i = 0; i < 64; i++) ASSERT_TRUE(pg_alloc(big, 1 << 20) != NULL);
#endif
    pg_arena_reset(big);
    ASSERT_EQ(pg_arena_used(big), 0);
    pg_arena_free(big);
}

typedef struct { int key, seq; } pair;
static int by_key(const void *a, const void *b) { return ((const pair *)a)->key - ((const pair *)b)->key; }
static void t_sort(void) {
    static pair x[10007];
    for (int i = 0; i < 10007; i++) x[i] = (pair){(int)((i * 7919LL) % 101), i};
    pg_sort(x, 10007, sizeof(*x), by_key);
    int ordered = 1;
    for (int i = 1; i < 10007; i++) ordered &= x[i - 1].key < x[i].key || (x[i - 1].key == x[i].key && x[i - 1].seq < x[i].seq);
    ASSERT_TRUE(ordered);
    pg_sort(x, 0, sizeof(*x), by_key);
}

static void t_json(pg_arena *a) {
    pg_val *o = pg_obj(a), *list = pg_arr(a);
    const double x[4] = {1.5, -0.1, NAN, 1e300};
    pg_set(a, o, "k", pg_int(a, -7));
    pg_set(a, o, "k", pg_int(a, 7)); /* replaces */
    pg_push(a, list, pg_str(a, "q\"\\\n\t\x01"));
    pg_push(a, list, pg_bool(a, 1));
    pg_push(a, list, NULL);
    pg_set(a, o, "l", list);
    pg_set(a, o, "v", pg_vec(a, x, 4, 2));
    size_t n;
    const char *s = pg_json(a, o, &n);
    ASSERT_STR(s, "{\"k\":7,\"l\":[\"q\\\"\\\\\\n\\t\\u0001\",true,null],\"v\":[[1.5,-0.1],[null,1.0000000000000001e+300]]}");
    ASSERT_EQ(n, strlen(s));
    ASSERT_EQ(pg_i(pg_get(o, "k")), 7);
    ASSERT_EQ(pg_len(pg_get(o, "v")), 2);
    ASSERT_NEAR(pg_fi(pg_get(o, "v"), 1), -0.1, 0);
    ASSERT_TRUE(pg_path(o, "l.1") != NULL && pg_b(pg_path(o, "l.1")));
    ASSERT_TRUE(!pg_b(pg_path(o, "l.2")) && !pg_path(o, "l.3"));
    ASSERT_TRUE(pg_path(o, "absent.0") == NULL);
    /* an invalid byte is escaped, a valid UTF-8 sequence is kept */
    ASSERT_STR(pg_json(a, pg_str(a, "\xc3\xa9\xff"), NULL), "\"\xc3\xa9\\u00ff\"");
}

/* every printed double reads back bit for bit */
static void t_roundtrip(pg_arena *a) {
    uint64_t state = 88172645463325252ull;
    for (int i = 0; i < 100000; i++) {
        state ^= state << 13; state ^= state >> 7; state ^= state << 17;
        double d;
        if (i & 1) memcpy(&d, &state, 8);
        else d = (double)(int64_t)(state % 2000000000ull - 1000000000ull) / 1e6;
        if (!isfinite(d)) continue;
        const size_t mark = pg_mark(a);
        size_t n;
        const char *s = pg_json(a, pg_num(a, d), &n), *next;
        const double back = pg_atod(s, s + n, &next);
        if (back != d || next != s + n || strtod(s, NULL) != d) {
            fprintf(stderr, "round trip of %.17g gave %s\n", d, s);
            _nfail++;
            return;
        }
        pg_release(a, mark);
    }
}

static void t_numbers(void) {
    static const char *const cases[] = {"0", "-0.5", "+.25", "3.", "1.2345678901234567890123", "4.9e-324", "1.7976931348623157e308",
                                        "2.2250738585072011e-308", "9007199254740993", "1e400", "123456789.123456789E-30"};
    for (size_t i = 0; i < sizeof(cases) / sizeof(*cases); i++) {
        const char *s = cases[i], *next;
        const double v = pg_atod(s, s + strlen(s), &next), w = strtod(s, NULL);
        ASSERT_TRUE(!memcmp(&v, &w, sizeof(v)));
        ASSERT_TRUE(next == s + strlen(s));
    }
    ASSERT_NEAR(pg_pf(" -1.5D+02 ", 10), -150, 0);
    ASSERT_TRUE(isnan(pg_pf("1.5x", 4)));
    ASSERT_TRUE(isnan(pg_pf("0x10", 4)));
    ASSERT_TRUE(isnan(pg_pf("", 0)));
    const char *s = "abc", *next;
    pg_atod(s, s + 3, &next);
    ASSERT_TRUE(next == s);
    ASSERT_EQ(pg_atoi(&"-42x"[0], &"-42x"[4], &next), -42);
    double v[4];
    ASSERT_EQ(pg_nums("a=1.0, b=-2D1 c", 15, v, 4), 2);
    ASSERT_NEAR(v[1], -20, 0);
    ASSERT_TRUE(pg_isnum("1.0E-3", 6) && !pg_isnum("1.0E-", 5));
    ASSERT_TRUE(pg_isint("-3", 2) && !pg_isint("-", 1) && !pg_isdigits("-3", 2));
}

static void t_text(pg_arena *a) {
    ASSERT_STR(pg_identifier(a, "6-31+G(d,p)"), "6-31-plus-g-d-p");
    ASSERT_STR(pg_identifier(a, "Maximum Force"), "maximum-force");
    ASSERT_STR(pg_collapse(a, "  a \t b\n\nc  ", 12), "a b c");
    pg_val *items = pg_split_items(a, "TS, CalcFC,Solvent=(a,b)", " ,");
    ASSERT_EQ(pg_len(items), 3);
    ASSERT_STR(pg_s(pg_at(items, 2)), "Solvent=(a,b)");
    ASSERT_STR(pg_unwrap(a, "(abc)"), "abc");
    ASSERT_STR(pg_unwrap(a, "a(b)"), "a(b)");
    ASSERT_EQ(pg_balanced("f(a(b)c)d", 9, 1), 8);
    ASSERT_EQ(pg_balanced("f(a", 3, 1), -1);
    const pg_text t = pg_index(a, "one\ntwo\n\nfour", 13);
    ASSERT_EQ(t.nl, 4);
    ASSERT_EQ(pg_line(&t, 1).n, 3);
    ASSERT_EQ(pg_lineno(&t, 9), 4);
    ASSERT_TRUE(pg_contains("abcabd", 6, "abd") && !pg_contains("abcabd", 5, "abd"));
    ASSERT_TRUE(pg_rfind("abab", 4, "ab") != NULL);
    char hex[65];
    pg_sha256("abc", 3, hex);
    ASSERT_STR(hex, "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    static const char block[] = "             1             2\n      1  0.100000D+01\n      2  0.200000D+01  0.300000D+01\n";
    const pg_text m = pg_index(a, block, sizeof(block) - 1);
    const pg_matrix x = pg_blocked_matrix(a, &m, 0, 2, 2, 1);
    ASSERT_TRUE(x.m != NULL);
    if (x.m) {
        ASSERT_NEAR(x.m[1], 2, 0);
        ASSERT_NEAR(x.m[2], 2, 0);
        ASSERT_NEAR(x.m[3], 3, 0);
    }
}

static void t_la(void) {
    const double s[9] = {4, 1, 2, 1, 3, 0, 2, 0, 5}, id[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double w[3], v[9], l[9], x[9], c[9], lt[9];
    pg_eigh(3, s, w, v);
    ASSERT_TRUE(w[0] <= w[1] && w[1] <= w[2]);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double av = 0;
            for (int k = 0; k < 3; k++) av += s[3 * i + k] * v[3 * k + j];
            ASSERT_NEAR(av, w[j] * v[3 * i + j], 1e-12);
        }
    ASSERT_EQ(pg_cholesky(3, s, l), 0);
    for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) lt[3 * i + j] = l[3 * j + i];
    pg_mm(l, lt, c, 3, 3, 3);
    for (int i = 0; i < 9; i++) ASSERT_NEAR(c[i], s[i], 1e-12);
    ASSERT_EQ(pg_solve(3, 3, s, id, x), 0);
    pg_mm(s, x, c, 3, 3, 3);
    for (int i = 0; i < 9; i++) ASSERT_NEAR(c[i], id[i], 1e-12);
    const double r[6] = {1, 2, 2, 4, 3, 6}; /* rank one */
    ASSERT_EQ(pg_rank(3, 2, r, 1e-10), 1);
    double u[6], sv[2], vt[4], pinv[6], p[9], q[6];
    pg_svd(3, 2, r, u, sv, vt);
    ASSERT_NEAR(sv[0], sqrt(70.0), 1e-12);
    ASSERT_NEAR(sv[1], 0, 1e-10);
    pg_pinv(3, 2, r, pinv);
    pg_mm(r, pinv, p, 3, 2, 3);
    pg_mm(p, r, q, 3, 3, 2);
    for (int i = 0; i < 6; i++) ASSERT_NEAR(q[i], r[i], 1e-10);
    const double singular[4] = {1, 1, 1, 1}, rhs[2] = {1, 2};
    ASSERT_TRUE(pg_solve(2, 1, singular, rhs, x) != 0);
}

int main(void) {
    pg_arena *a = pg_arena_new();
    t_arena();
    t_sort();
    t_json(a);
    t_roundtrip(a);
    t_numbers();
    t_text(a);
    t_la();
    pg_arena_free(a);
    return TEST_END();
}
