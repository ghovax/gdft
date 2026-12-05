/* Monomials of one degree and how an operation moves them. */
#include "sym.h"

int pg_sym_powers(int degree, int (*powers)[3]) {
    int n = 0;
    for (int a = degree; a >= 0; a--)
        for (int b = degree - a; b >= 0; b--) {
            if (powers) { powers[n][0] = a; powers[n][1] = b; powers[n][2] = degree - a - b; }
            n++;
        }
    return n;
}
/* position of x^a y^b z^c among the powers of its degree */
static inline int position(int degree, int a, int b) {
    const int skip = degree - a;
    return skip * (skip + 1) / 2 + (degree - a - b);
}
void pg_sym_rotated(const double *R, int degree, double *U) {
    const size_t mark = pg_mark(pg_tmp());
    const int n = pg_sym_powers(degree, NULL);
    int(*powers)[3] = pg_alloc_raw(pg_tmp(), (size_t)n * sizeof(*powers));
    pg_sym_powers(degree, powers);
    double *cur = pg_alloc_raw(pg_tmp(), (size_t)n * sizeof(double)), *next = pg_alloc_raw(pg_tmp(), (size_t)n * sizeof(double));
    memset(U, 0, (size_t)n * (size_t)n * sizeof(double));
    for (int p = 0; p < n; p++) {
        /* product over x, y, z of (sum_j R[j][i] u_j) ^ power[i], one factor at a time */
        int d = 0;
        cur[0] = 1;
        for (int i = 0; i < 3; i++)
            for (int e = 0; e < powers[p][i]; e++, d++) {
                const int size = pg_sym_powers(d, NULL), up = pg_sym_powers(d + 1, NULL);
                memset(next, 0, (size_t)up * sizeof(double));
                int t = 0;
                for (int a = d; a >= 0; a--)
                    for (int b = d - a; b >= 0; b--, t++) {
                        if (t >= size || cur[t] == 0) continue;
                        for (int j = 0; j < 3; j++) {
                            const double r = R[3 * j + i];
                            if (fabs(r) > 1e-14) next[position(d + 1, a + (j == 0), b + (j == 1))] += cur[t] * r;
                        }
                    }
                memcpy(cur, next, (size_t)up * sizeof(double));
            }
        for (int q = 0; q < n; q++) U[q * n + p] = cur[q];
    }
    pg_release(pg_tmp(), mark);
}
