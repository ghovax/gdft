/* The regular-expression engine, against what Python's re gives for the same pattern and text. */
#include "test.h"
#include <stdint.h>

/* the match of group g, or NULL when there is none */
static const char *grp(pg_arena *a, const char *pattern, int flags, const char *s, int g) {
    pg_re *r = pg_re_new(pattern, flags);
    if (!r) return "(bad pattern)";
    pg_match m;
    const char *out = NULL;
    if (pg_re_search(r, s, strlen(s), 0, &m) && m.b[g] != SIZE_MAX) out = pg_dup(a, s + m.b[g], m.e[g] - m.b[g]);
    pg_re_free(r);
    return out;
}

int main(void) {
    pg_arena *a = pg_arena_new();
    ASSERT_STR(grp(a, "E\\(\\w+\\) =\\s+(-?\\d+\\.\\d+)", 0, " SCF Done:  E(RHF) =  -1.5 A.U.", 1), "-1.5");
    ASSERT_STR(grp(a, "a.*?b", 0, "a1b2b", 0), "a1b");
    ASSERT_STR(grp(a, "a.*b", 0, "a1b2b", 0), "a1b2b");
    ASSERT_STR(grp(a, "^\\s*two$", PG_RE_M, "one\n  two\nthree", 0), "  two");
    ASSERT_TRUE(grp(a, "^two", 0, "one\ntwo", 0) == NULL);
    ASSERT_STR(grp(a, "a.b", PG_RE_S, "a\nb", 0), "a\nb");
    ASSERT_TRUE(grp(a, "a.b", 0, "a\nb", 0) == NULL);
    ASSERT_STR(grp(a, "normal", PG_RE_I, "NORMAL end", 0), "NORMAL");
    ASSERT_STR(grp(a, "(foo|bar)+baz", 0, "xfoobarbaz", 0), "foobarbaz");
    ASSERT_STR(grp(a, "\\bcat\\b", 0, "concat cat", 0), "cat");
    ASSERT_STR(grp(a, "x(?=y)", 0, "xzxy", 0), "x");
    ASSERT_STR(grp(a, "x(?!y)\\w", 0, "xyxz", 0), "xz");
    ASSERT_STR(grp(a, "(?<=ab)c\\d", 0, "abc1", 0), "c1");
    ASSERT_STR(grp(a, "(?<!ab)c\\d", 0, "abc1 zc2", 0), "c2");
    ASSERT_STR(grp(a, "(\\w)\\1", 0, "abccd", 0), "cc");
    ASSERT_STR(grp(a, "\\d{2,3}", 0, "1 22 4444", 0), "22");
    ASSERT_STR(grp(a, "[^a-c]+", 0, "abcxyzab", 0), "xyz");
    ASSERT_TRUE(grp(a, "(x)?y", 0, "y", 1) == NULL);
    ASSERT_STR(grp(a, PG_NUMBER, 0, "v = -1.25D-03 end", 0), "-1.25D-03");
    ASSERT_TRUE(pg_re_new("(unclosed", 0) == NULL);
    ASSERT_TRUE(pg_re_has("b+", 0, "abbb", 4));
    ASSERT_TRUE(pg_rx("b+", 0) == pg_rx("b+", 0));
    pg_match m;
    const pg_re *r = pg_rx("\\d+", 0);
    ASSERT_TRUE(pg_re_at(r, "a12", 3, 1, &m) && m.e[0] == 3);
    ASSERT_TRUE(!pg_re_at(r, "a12", 3, 0, &m));
    ASSERT_TRUE(!pg_re_search(r, "a12", 1, 0, &m)); /* the given length bounds the search */
    /* a literal at every offset, across the blocks the vector scan reads and its tail */
    const pg_re *lit = pg_rx("needle", 0);
    char text[256];
    for (size_t at = 0; at + 6 <= 200; at++) {
        memset(text, 'n', sizeof(text));
        memcpy(text + at, "needle", 6);
        ASSERT_TRUE(pg_re_search(lit, text, 200, 0, &m) && m.b[0] == at);
        ASSERT_TRUE(!pg_re_search(lit, text, at + 5, 0, &m));
        ASSERT_TRUE(!pg_re_search(lit, text, 200, at + 1, &m));
    }
    pg_arena_free(a);
    return TEST_END();
}
