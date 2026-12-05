/* A stable merge sort over the scratch arena: libc's qsort allocates on the heap on some platforms. */
#include "pgauss/pg_mem.h"
#include <string.h>

static void merge_sort(char *x, char *tmp, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    const size_t half = n / 2;
    char *right = x + half * size;
    merge_sort(x, tmp, half, size, cmp);
    merge_sort(right, tmp, n - half, size, cmp);
    if (cmp(right - size, right) <= 0) return; /* already in order */
    memcpy(tmp, x, half * size);
    const char *a = tmp, *a_end = tmp + half * size, *b = right, *b_end = x + n * size;
    for (char *out = x; a < a_end; out += size) {
        if (b < b_end && cmp(b, a) < 0) {
            memcpy(out, b, size);
            b += size;
        } else {
            memcpy(out, a, size);
            a += size;
        }
    }
}
void pg_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    if (n < 2) return;
    const size_t mark = pg_mark(pg_tmp());
    merge_sort(base, pg_alloc_raw(pg_tmp(), (n / 2) * size), n, size, cmp);
    pg_release(pg_tmp(), mark);
}
