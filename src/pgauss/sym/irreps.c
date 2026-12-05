/* Irreducible characters split out of the polynomial representations. */
#include "sym.h"

static int close_enough(const double *a, const double *b, int n) {
    for (int i = 0; i < n; i++) if (!(fabs(a[i] - b[i]) <= 1e-5 + 1e-5 * fabs(b[i]))) return 0;
    return 1;
}
int pg_sym_irreps(pg_arena *a, const double *local, int order, pg_irrep **out) {
    pg_irrep *found = pg_alloc(a, SYM_MAXOPS * sizeof(*found));
    int nfound = 0;
    double total = 0;
    const size_t mark = pg_mark(pg_tmp());
    for (int degree = 0; degree <= 12 / 2 + 2; degree++) {
        const int size = pg_sym_powers(degree, NULL), s2 = size * size;
        double *base = pg_alloc_raw(pg_tmp(), (size_t)order * (size_t)s2 * sizeof(double));
        for (int g = 0; g < order; g++) pg_sym_rotated(local + 9 * g, degree, base + (size_t)g * s2);
        for (int twisted = 0; twisted < 2; twisted++) {
            const size_t inner = pg_mark(pg_tmp());
            double *m = pg_alloc_raw(pg_tmp(), (size_t)order * (size_t)s2 * sizeof(double));
            double *gram = pg_alloc(pg_tmp(), (size_t)s2 * sizeof(double));
            for (int g = 0; g < order; g++) {
                const double s = twisted ? (det33(local + 9 * g) > 0 ? 1 : -1) : 1;
                double *d = m + (size_t)g * s2;
                for (int i = 0; i < s2; i++) d[i] = base[(size_t)g * s2 + i] * s;
                for (int k = 0; k < size; k++)
                    for (int i = 0; i < size; i++)
                        for (int j = 0; j < size; j++) gram[i * size + j] += d[k * size + i] * d[k * size + j];
            }
            /* orthogonal form through the invariant inner product: d -> L^T d L^-T */
            double *l = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double)), *root = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double));
            double *inv = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double)), *id = pg_alloc(pg_tmp(), (size_t)s2 * sizeof(double));
            double *t = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double));
            if (pg_cholesky(size, gram, l)) { pg_release(pg_tmp(), mark); return -1; }
            for (int i = 0; i < size; i++) { id[i * size + i] = 1; for (int j = 0; j < size; j++) root[i * size + j] = l[j * size + i]; }
            pg_solve(size, size, root, id, inv);
            for (int g = 0; g < order; g++) {
                pg_mm(root, m + (size_t)g * s2, t, size, size, size);
                pg_mm(t, inv, m + (size_t)g * s2, size, size, size);
            }
            double *mix = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double)), *com = pg_alloc(pg_tmp(), (size_t)s2 * sizeof(double));
            for (int i = 0; i < size; i++)
                for (int j = 0; j < size; j++) mix[i * size + j] = i == j ? 2 * (i + 1.0) : 0.1;
            double *dt = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double)), *u = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double));
            for (int g = 0; g < order; g++) {
                const double *d = m + (size_t)g * s2;
                for (int i = 0; i < size; i++) for (int j = 0; j < size; j++) dt[i * size + j] = d[j * size + i];
                pg_mm(d, mix, t, size, size, size);
                pg_mm(t, dt, u, size, size, size);
                for (int i = 0; i < s2; i++) com[i] += u[i];
            }
            double *values = pg_alloc_raw(pg_tmp(), (size_t)size * sizeof(double)), *vectors = pg_alloc_raw(pg_tmp(), (size_t)s2 * sizeof(double));
            pg_eigh(size, com, values, vectors);
            double biggest = 1;
            for (int i = 0; i < size; i++) if (fabs(values[i]) > biggest) biggest = fabs(values[i]);
            double *chars = pg_alloc_raw(pg_tmp(), (size_t)order * sizeof(double));
            double *dv = pg_alloc_raw(pg_tmp(), (size_t)size * sizeof(double));
            for (int start = 0; start < size;) {
                int stop = start + 1;
                while (stop < size && fabs(values[stop] - values[start]) < 1e-6 * biggest) stop++;
                for (int g = 0; g < order; g++) {
                    const double *d = m + (size_t)g * s2;
                    double tr = 0;
                    for (int c = start; c < stop; c++) {
                        for (int i = 0; i < size; i++) {
                            double x = 0;
                            for (int j = 0; j < size; j++) x += d[i * size + j] * vectors[j * size + c];
                            dv[i] = x;
                        }
                        for (int i = 0; i < size; i++) tr += vectors[i * size + c] * dv[i];
                    }
                    chars[g] = tr;
                }
                double norm = 0;
                for (int g = 0; g < order; g++) norm += chars[g] * chars[g];
                norm /= order;
                int seen = 0;
                for (int k = 0; k < nfound && !seen; k++) seen = close_enough(chars, found[k].characters, order);
                const int dim = stop - start;
                if (!seen && nfound < SYM_MAXOPS) {
                    double *keep = pg_alloc_raw(a, (size_t)order * sizeof(double));
                    memcpy(keep, chars, (size_t)order * sizeof(double));
                    found[nfound++] = (pg_irrep){"", dim, keep, NULL};
                    total += dim * dim / norm;
                }
                start = stop;
            }
            pg_release(pg_tmp(), inner);
            if (fabs(total - order) < 1e-6) {
                pg_release(pg_tmp(), mark);
                *out = found;
                return nfound;
            }
        }
    }
    pg_release(pg_tmp(), mark);
    return -1;
}
