/* Redundant internal coordinates: connectivity from covalent radii, fragments joined by their closest contacts. */
#include "ic.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double PI_F = 3.14159265358979323846;
static const double BOND_SCL = 1.3; /* bond when closer than this times the radius sum */
static const double JOIN_SCL = 1.3; /* inter-fragment contacts within this of the closest one */
static const double LIN_COS = -0.9962; /* cos 175 degrees */
static const double REOPEN_COS = -0.866; /* cos 150 degrees */
static const double SIN_MIN = 0.1; /* a torsion needs both of its angles away from linearity */
static const double PLAN_SUM = 6.1; /* angle sum in radians above which a three-fold center is planar */

/* covalent radii in angstrom up to xenon: Cordero et al., Dalton Trans. 2008, 2832 */
static double cov_rad(int z) {
    static const double ang[55] = {
        0.7,
        0.31,
        0.28,
        1.28,
        0.96,
        0.84,
        0.76,
        0.71,
        0.66,
        0.57,
        0.58,
        1.66,
        1.41,
        1.21,
        1.11,
        1.07,
        1.05,
        1.02,
        1.06,
        2.03,
        1.76,
        1.70,
        1.60,
        1.53,
        1.39,
        1.50,
        1.42,
        1.38,
        1.24,
        1.32,
        1.22,
        1.22,
        1.20,
        1.19,
        1.20,
        1.20,
        1.16,
        2.20,
        1.95,
        1.90,
        1.75,
        1.64,
        1.54,
        1.47,
        1.46,
        1.42,
        1.39,
        1.45,
        1.44,
        1.42,
        1.39,
        1.39,
        1.38,
        1.39,
        1.40,
    };
    return 1.8897261246257702 * (z > 0 && z < 55 ? ang[z] : 1.4);
}

static void sub3(const double *a, const double *b, double *o) {
    for (int k = 0; k < 3; k++)
        o[k] = a[k] - b[k];
}

static double dot3(const double *a, const double *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void cross3(const double *a, const double *b, double *o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static double unit3(double *v) {
    const double len = sqrt(dot3(v, v));
    for (int k = 0; k < 3; k++)
        v[k] /= len > 0.0 ? len : 1.0;
    return len;
}

static double ang_cos(const double *x, int a, int v, int c) {
    double u[3], w[3];
    sub3(x + 3 * a, x + 3 * v, u), sub3(x + 3 * c, x + 3 * v, w);
    unit3(u), unit3(w);
    const double d = dot3(u, w);
    return d > 1.0 ? 1.0 : d < -1.0 ? -1.0
                                       : d;
}

static int find_root(int *parent, int a) {
    while (parent[a] != a)
        a = parent[a] = parent[parent[a]];
    return a;
}

typedef struct {
    gdft_ic *ic;
    int n, cap;
} iclist_t;

static int push(iclist_t *l, int kind, int a, int b, int c, int d, int weak, const double *e) {
    if (l->n == l->cap) {
        const int cap = l->cap ? 2 * l->cap : 64;
        gdft_ic *grown = realloc(l->ic, (size_t)cap * sizeof(*grown));
        if (!grown)
            return 1;
        l->ic = grown, l->cap = cap;
    }
    gdft_ic *x = &l->ic[l->n++];
    *x = (gdft_ic) { kind, { a, b, c, d }, weak, { 0.0, 0.0, 0.0 } };
    if (e)
        memcpy(x->e, e, 3 * sizeof(double));
    return 0;
}

int gdft_ic_init(int natm, const int *z, const double *x, gdft_ic **out) {
    *out = NULL;
    /* adj: 0 unbonded, 1 covalent, 2 joins fragments */
    char *adj = calloc((size_t)natm * (size_t)natm, 1);
    int *parent = malloc((size_t)natm * sizeof(int)), *nbr = malloc((size_t)natm * sizeof(int));
    iclist_t l = { NULL, 0, 0 };
    int bad = !adj || !parent || !nbr;
    for (int a = 0; !bad && a < natm; a++)
        parent[a] = a;
    for (int a = 0; !bad && a < natm; a++)
        for (int b = 0; b < a; b++) {
            double d[3];
            sub3(x + 3 * a, x + 3 * b, d);
            if (sqrt(dot3(d, d)) > BOND_SCL * (cov_rad(z[a]) + cov_rad(z[b])))
                continue;
            adj[a * natm + b] = adj[b * natm + a] = 1;
            parent[find_root(parent, a)] = find_root(parent, b);
        }
    while (!bad) {
        double best = 1e30;
        int fa = -1, fb = -1;
        for (int a = 0; a < natm; a++)
            for (int b = 0; b < a; b++) {
                double d[3];
                sub3(x + 3 * a, x + 3 * b, d);
                if (find_root(parent, a) != find_root(parent, b) && dot3(d, d) < best)
                    best = dot3(d, d), fa = find_root(parent, a), fb = find_root(parent, b);
            }
        if (fa < 0)
            break;
        for (int a = 0; a < natm; a++)
            for (int b = 0; b < natm; b++) {
                double d[3];
                sub3(x + 3 * a, x + 3 * b, d);
                if (find_root(parent, a) == fa && find_root(parent, b) == fb && dot3(d, d) <= JOIN_SCL * JOIN_SCL * best)
                    adj[a * natm + b] = adj[b * natm + a] = 2;
            }
        parent[fa] = fb;
    }
    for (int a = 0; !bad && a < natm; a++)
        for (int b = a + 1; b < natm; b++)
            if (adj[a * natm + b])
                bad |= push(&l, GDFT_IC_BOND, a, b, 0, 0, adj[a * natm + b] == 2, NULL);
    for (int v = 0; !bad && v < natm; v++) {
        int cnt = 0;
        for (int a = 0; a < natm; a++)
            if (adj[v * natm + a])
                nbr[cnt++] = a;
        double sum = 0.0;
        for (int p = 0; p < cnt; p++)
            for (int q = p + 1; q < cnt; q++) {
                const int a = nbr[p], c = nbr[q];
                const int weak = adj[v * natm + a] == 2 || adj[v * natm + c] == 2;
                const double cs = ang_cos(x, a, v, c);
                sum += acos(cs);
                if (cs > LIN_COS) {
                    bad |= push(&l, GDFT_IC_ANGLE, a, v, c, 0, weak, NULL);
                    continue;
                }
                double axis[3], e1[3], e2[3], probe[3] = { 0.0, 0.0, 0.0 };
                sub3(x + 3 * c, x + 3 * a, axis);
                unit3(axis);
                int small = 0;
                for (int k = 1; k < 3; k++)
                    if (fabs(axis[k]) < fabs(axis[small]))
                        small = k;
                probe[small] = 1.0;
                cross3(axis, probe, e1), unit3(e1);
                cross3(axis, e1, e2), unit3(e2);
                bad |= push(&l, GDFT_IC_LIN, a, v, c, 0, weak, e1);
                bad |= push(&l, GDFT_IC_LIN, a, v, c, 0, weak, e2);
            }
        /* a planar three-fold center has no torsion of its own for the out-of-plane motion */
        if (cnt == 3 && sum > PLAN_SUM && fabs(ang_cos(x, nbr[0], nbr[1], nbr[2])) < 0.99)
            bad |= push(&l, GDFT_IC_TORS, v, nbr[0], nbr[1], nbr[2], 0, NULL);
    }
    for (int b = 0; !bad && b < natm; b++)
        for (int c = b + 1; c < natm; c++) {
            if (!adj[b * natm + c])
                continue;
            for (int a = 0; a < natm; a++) {
                if (a == c || !adj[a * natm + b])
                    continue;
                const double c1 = ang_cos(x, a, b, c);
                if (sqrt(1.0 - c1 * c1) < SIN_MIN)
                    continue;
                for (int d = 0; d < natm; d++) {
                    if (d == b || d == a || !adj[d * natm + c])
                        continue;
                    const double c2 = ang_cos(x, b, c, d);
                    if (sqrt(1.0 - c2 * c2) < SIN_MIN)
                        continue;
                    const int weak = adj[a * natm + b] == 2 || adj[b * natm + c] == 2 || adj[c * natm + d] == 2;
                    bad |= push(&l, GDFT_IC_TORS, a, b, c, d, weak, NULL);
                }
            }
        }
    free(adj), free(parent), free(nbr);
    if (bad) {
        free(l.ic);
        return 0;
    }
    *out = l.ic;
    return l.n;
}

static void put(double *row, int atom, double scl, const double *v) {
    for (int k = 0; k < 3; k++)
        row[3 * atom + k] += scl * v[k];
}

void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const double *x, double *q, double *b) {
    const int dof = 3 * natm;
    if (b)
        memset(b, 0, (size_t)nq * (size_t)dof * sizeof(double));
    for (int i = 0; i < nq; i++) {
        const gdft_ic *c = &ic[i];
        const int *at = c->at;
        double *row = b ? b + (size_t)i * (size_t)dof : NULL;
        if (c->kind == GDFT_IC_BOND) {
            double u[3];
            sub3(x + 3 * at[0], x + 3 * at[1], u);
            q[i] = unit3(u);
            if (row)
                put(row, at[0], 1.0, u), put(row, at[1], -1.0, u);
        } else if (c->kind != GDFT_IC_TORS) {
            double u[3], w[3], da[3], dc[3];
            sub3(x + 3 * at[0], x + 3 * at[1], u), sub3(x + 3 * at[2], x + 3 * at[1], w);
            const double ru = unit3(u), rw = unit3(w);
            if (c->kind == GDFT_IC_ANGLE) {
                double cs = dot3(u, w);
                cs = cs > 1.0 ? 1.0 : cs < -1.0 ? -1.0
                                                   : cs;
                const double sn = sqrt(1.0 - cs * cs) > 1e-8 ? sqrt(1.0 - cs * cs) : 1e-8;
                q[i] = acos(cs);
                for (int k = 0; k < 3; k++)
                    da[k] = (cs * u[k] - w[k]) / (ru * sn), dc[k] = (cs * w[k] - u[k]) / (rw * sn);
            } else {
                q[i] = dot3(u, c->e) + dot3(w, c->e);
                for (int k = 0; k < 3; k++)
                    da[k] = (c->e[k] - dot3(u, c->e) * u[k]) / ru, dc[k] = (c->e[k] - dot3(w, c->e) * w[k]) / rw;
            }
            if (row)
                put(row, at[0], 1.0, da), put(row, at[2], 1.0, dc), put(row, at[1], -1.0, da), put(row, at[1], -1.0, dc);
        } else {
            /* Blondel and Karplus form, free of the singularity at 0 and pi */
            double f[3], g[3], h[3], m[3], n[3], nm[3];
            sub3(x + 3 * at[0], x + 3 * at[1], f), sub3(x + 3 * at[1], x + 3 * at[2], g);
            sub3(x + 3 * at[3], x + 3 * at[2], h);
            cross3(f, g, m), cross3(h, g, n), cross3(n, m, nm);
            const double lg = sqrt(dot3(g, g));
            double mm = dot3(m, m), nn = dot3(n, n);
            q[i] = atan2(dot3(nm, g) / lg, dot3(m, n));
            mm = mm > 1e-12 ? mm : 1e-12, nn = nn > 1e-12 ? nn : 1e-12;
            const double fg = dot3(f, g) / (mm * lg), hg = dot3(h, g) / (nn * lg);
            if (row) {
                put(row, at[0], -lg / mm, m);
                put(row, at[3], lg / nn, n);
                put(row, at[1], lg / mm + fg, m), put(row, at[1], -hg, n);
                put(row, at[2], -fg, m), put(row, at[2], -lg / nn + hg, n);
            }
        }
    }
}

void gdft_ic_dq(const gdft_ic *ic, int nq, const double *qa, const double *qb, double *d) {
    for (int i = 0; i < nq; i++) {
        double v = qa[i] - qb[i];
        if (ic[i].kind == GDFT_IC_TORS)
            v -= 2.0 * PI_F * floor((v + PI_F) / (2.0 * PI_F));
        d[i] = v;
    }
}

int gdft_ic_stale(const gdft_ic *ic, int nq, const double *x) {
    for (int i = 0; i < nq; i++) {
        if (ic[i].kind != GDFT_IC_ANGLE && ic[i].kind != GDFT_IC_LIN)
            continue;
        const double cs = ang_cos(x, ic[i].at[0], ic[i].at[1], ic[i].at[2]);
        if (ic[i].kind == GDFT_IC_ANGLE ? cs < LIN_COS : cs > REOPEN_COS)
            return 1;
    }
    return 0;
}

double gdft_ic_fc(const gdft_ic *c) {
    if (c->kind == GDFT_IC_BOND)
        return c->weak ? 0.025 : 0.5;
    if (c->kind == GDFT_IC_TORS)
        return c->weak ? 0.006 : 0.05;
    return c->weak ? 0.020 : 0.2;
}
