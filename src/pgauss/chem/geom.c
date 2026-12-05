#include "pgauss/pg_la.h"
#include "pgauss/pg_mol.h"
#include <math.h>
#include <string.h>

static inline void sub(const double *a, const double *b, double *c) { for (int k = 0; k < 3; k++) c[k] = a[k] - b[k]; }
static inline double dot(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static inline void cross(const double *a, const double *b, double *c) {
    c[0] = a[1] * b[2] - a[2] * b[1]; c[1] = a[2] * b[0] - a[0] * b[2]; c[2] = a[0] * b[1] - a[1] * b[0];
}
double pg_measure(const char *function, const int *atoms, int natoms, const double *xyz, int total) {
    for (int i = 0; i < natoms; i++) if (atoms[i] < 1 || atoms[i] > total) return NAN;
#define P(i) (xyz + 3 * (atoms[i] - 1))
    if (!strcmp(function, "R") && natoms >= 2) {
        double d[3];
        sub(P(0), P(1), d);
        return sqrt(dot(d, d));
    }
    if (!strcmp(function, "A") && natoms >= 3) {
        double u[3], v[3];
        sub(P(0), P(1), u); sub(P(2), P(1), v);
        double c = dot(u, v) / sqrt(dot(u, u)) / sqrt(dot(v, v));
        return acos(c > 1 ? 1 : c < -1 ? -1 : c);
    }
    if (!strcmp(function, "D") && natoms >= 4) {
        double b1[3], b2[3], b3[3], n1[3], n2[3], m[3];
        sub(P(1), P(0), b1); sub(P(2), P(1), b2); sub(P(3), P(2), b3);
        cross(b1, b2, n1); cross(b2, b3, n2); cross(n1, n2, m);
        return atan2(dot(m, b2) / sqrt(dot(b2, b2)), dot(n1, n2));
    }
    if (strlen(function) == 1 && strchr("XYZ", *function) && natoms >= 1) return P(0)[*function - 'X'];
    if (!strcmp(function + 1, "Cntr") && strchr("XYZ", *function)) {
        int k = *function - 'X', n = natoms ? natoms : total;
        double s = 0;
        for (int i = 0; i < n; i++) s += natoms ? P(i)[k] : xyz[3 * i + k];
        return s / n;
    }
    if (!strcmp(function, "DotDiff") && natoms >= 4) {
        double u[3], v[3];
        sub(P(0), P(1), u); sub(P(2), P(3), v);
        return dot(u, v);
    }
    return NAN;
#undef P
}
double pg_dihedral(const double *xyz, int total, const int atoms[4]) {
    for (int i = 0; i < 4; i++) for (int k = i + 1; k < 4; k++) if (atoms[i] == atoms[k]) return NAN;
    return pg_measure("D", atoms, 4, xyz, total) * 180.0 / M_PI;
}
/* unit normal of a set's least-squares plane: the direction of least variance */
static int normal(const double *xyz, const int *atoms, int n, double out[3]) {
    if (n < 3) return -1;
    double c[3] = {0}, s[9] = {0}, w[3], v[9];
    for (int i = 0; i < n; i++) for (int k = 0; k < 3; k++) c[k] += xyz[3 * (atoms[i] - 1) + k] / n;
    for (int i = 0; i < n; i++) {
        double d[3];
        sub(xyz + 3 * (atoms[i] - 1), c, d);
        for (int p = 0; p < 3; p++) for (int q = 0; q < 3; q++) s[3 * p + q] += d[p] * d[q];
    }
    pg_eigh(3, s, w, v);
    for (int k = 0; k < 3; k++) out[k] = v[3 * k];
    return 0;
}
double pg_plane_angle(const double *xyz, const int *first, int nfirst, const int *second, int nsecond) {
    double a[3], b[3];
    if (normal(xyz, first, nfirst, a) || normal(xyz, second, nsecond, b)) return NAN;
    double c = fabs(dot(a, b));
    return acos(c > 1 ? 1 : c) * 180.0 / M_PI;
}
