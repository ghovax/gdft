/* Redundant internal coordinates: connectivity from covalent radii, fragments joined by their closest contacts. */
#include "ic.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const float PI_F = 3.14159265358979323846f;
static const float BOND_SCL = 1.3f; /* bond when closer than this times the radius sum */
static const float JOIN_SCL = 1.3f; /* inter-fragment contacts within this of the closest one */
static const float LIN_COS = -0.9962f; /* cos 175 degrees */
static const float REOPEN_COS = -0.866f; /* cos 150 degrees */
static const float SIN_MIN = 0.1f; /* a torsion needs both of its angles away from linearity */
static const float PLAN_SUM = 6.1f; /* angle sum in radians above which a three-fold center is planar */

/* covalent radii in angstrom up to xenon: Cordero et al., Dalton Trans. 2008, 2832 */
static float cov_rad(int z) {
    static const float ang[55] = {
        0.7f,
        0.31f,
        0.28f,
        1.28f,
        0.96f,
        0.84f,
        0.76f,
        0.71f,
        0.66f,
        0.57f,
        0.58f,
        1.66f,
        1.41f,
        1.21f,
        1.11f,
        1.07f,
        1.05f,
        1.02f,
        1.06f,
        2.03f,
        1.76f,
        1.70f,
        1.60f,
        1.53f,
        1.39f,
        1.50f,
        1.42f,
        1.38f,
        1.24f,
        1.32f,
        1.22f,
        1.22f,
        1.20f,
        1.19f,
        1.20f,
        1.20f,
        1.16f,
        2.20f,
        1.95f,
        1.90f,
        1.75f,
        1.64f,
        1.54f,
        1.47f,
        1.46f,
        1.42f,
        1.39f,
        1.45f,
        1.44f,
        1.42f,
        1.39f,
        1.39f,
        1.38f,
        1.39f,
        1.40f,
    };
    return 1.8897261246257702f * (z > 0 && z < 55 ? ang[z] : 1.4f);
}

static void sub3(const float *a, const float *b, float *o) {
    for (int k = 0; k < 3; k++)
        o[k] = a[k] - b[k];
}

static float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

static void cross3(const float *a, const float *b, float *o) {
    o[0] = a[1] * b[2] - a[2] * b[1];
    o[1] = a[2] * b[0] - a[0] * b[2];
    o[2] = a[0] * b[1] - a[1] * b[0];
}

static float unit3(float *v) {
    const float len = sqrtf(dot3(v, v));
    for (int k = 0; k < 3; k++)
        v[k] /= len > 0.0f ? len : 1.0f;
    return len;
}

static float ang_cos(const float *x, int a, int v, int c) {
    float u[3], w[3];
    sub3(x + 3 * a, x + 3 * v, u), sub3(x + 3 * c, x + 3 * v, w);
    unit3(u), unit3(w);
    const float d = dot3(u, w);
    return d > 1.0f ? 1.0f : d < -1.0f ? -1.0f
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

static int push(iclist_t *l, int kind, int a, int b, int c, int d, int weak, const float *e) {
    if (l->n == l->cap) {
        const int cap = l->cap ? 2 * l->cap : 64;
        gdft_ic *grown = realloc(l->ic, (size_t)cap * sizeof(*grown));
        if (!grown)
            return 1;
        l->ic = grown, l->cap = cap;
    }
    gdft_ic *x = &l->ic[l->n++];
    *x = (gdft_ic) { kind, { a, b, c, d }, weak, { 0.0f, 0.0f, 0.0f } };
    if (e)
        memcpy(x->e, e, 3 * sizeof(float));
    return 0;
}

int gdft_ic_init(int natm, const int *z, const float *x, gdft_ic **out) {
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
            float d[3];
            sub3(x + 3 * a, x + 3 * b, d);
            if (sqrtf(dot3(d, d)) > BOND_SCL * (cov_rad(z[a]) + cov_rad(z[b])))
                continue;
            adj[a * natm + b] = adj[b * natm + a] = 1;
            parent[find_root(parent, a)] = find_root(parent, b);
        }
    while (!bad) {
        float best = 1e30f;
        int fa = -1, fb = -1;
        for (int a = 0; a < natm; a++)
            for (int b = 0; b < a; b++) {
                float d[3];
                sub3(x + 3 * a, x + 3 * b, d);
                if (find_root(parent, a) != find_root(parent, b) && dot3(d, d) < best)
                    best = dot3(d, d), fa = find_root(parent, a), fb = find_root(parent, b);
            }
        if (fa < 0)
            break;
        for (int a = 0; a < natm; a++)
            for (int b = 0; b < natm; b++) {
                float d[3];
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
        float sum = 0.0f;
        for (int p = 0; p < cnt; p++)
            for (int q = p + 1; q < cnt; q++) {
                const int a = nbr[p], c = nbr[q];
                const int weak = adj[v * natm + a] == 2 || adj[v * natm + c] == 2;
                const float cs = ang_cos(x, a, v, c);
                sum += acosf(cs);
                if (cs > LIN_COS) {
                    bad |= push(&l, GDFT_IC_ANGLE, a, v, c, 0, weak, NULL);
                    continue;
                }
                float axis[3], e1[3], e2[3], probe[3] = { 0.0f, 0.0f, 0.0f };
                sub3(x + 3 * c, x + 3 * a, axis);
                unit3(axis);
                int small = 0;
                for (int k = 1; k < 3; k++)
                    if (fabsf(axis[k]) < fabsf(axis[small]))
                        small = k;
                probe[small] = 1.0f;
                cross3(axis, probe, e1), unit3(e1);
                cross3(axis, e1, e2), unit3(e2);
                bad |= push(&l, GDFT_IC_LIN, a, v, c, 0, weak, e1);
                bad |= push(&l, GDFT_IC_LIN, a, v, c, 0, weak, e2);
            }
        /* a planar three-fold center has no torsion of its own for the out-of-plane motion */
        if (cnt == 3 && sum > PLAN_SUM && fabsf(ang_cos(x, nbr[0], nbr[1], nbr[2])) < 0.99f)
            bad |= push(&l, GDFT_IC_TORS, v, nbr[0], nbr[1], nbr[2], 0, NULL);
    }
    for (int b = 0; !bad && b < natm; b++)
        for (int c = b + 1; c < natm; c++) {
            if (!adj[b * natm + c])
                continue;
            for (int a = 0; a < natm; a++) {
                if (a == c || !adj[a * natm + b])
                    continue;
                const float c1 = ang_cos(x, a, b, c);
                if (sqrtf(1.0f - c1 * c1) < SIN_MIN)
                    continue;
                for (int d = 0; d < natm; d++) {
                    if (d == b || d == a || !adj[d * natm + c])
                        continue;
                    const float c2 = ang_cos(x, b, c, d);
                    if (sqrtf(1.0f - c2 * c2) < SIN_MIN)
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

static void put(float *row, int atom, float scl, const float *v) {
    for (int k = 0; k < 3; k++)
        row[3 * atom + k] += scl * v[k];
}

void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const float *x, float *q, float *b) {
    const int dof = 3 * natm;
    if (b)
        memset(b, 0, (size_t)nq * (size_t)dof * sizeof(float));
    for (int i = 0; i < nq; i++) {
        const gdft_ic *c = &ic[i];
        const int *at = c->at;
        float *row = b ? b + (size_t)i * (size_t)dof : NULL;
        if (c->kind == GDFT_IC_BOND) {
            float u[3];
            sub3(x + 3 * at[0], x + 3 * at[1], u);
            q[i] = unit3(u);
            if (row)
                put(row, at[0], 1.0f, u), put(row, at[1], -1.0f, u);
        } else if (c->kind != GDFT_IC_TORS) {
            float u[3], w[3], da[3], dc[3];
            sub3(x + 3 * at[0], x + 3 * at[1], u), sub3(x + 3 * at[2], x + 3 * at[1], w);
            const float ru = unit3(u), rw = unit3(w);
            if (c->kind == GDFT_IC_ANGLE) {
                float cs = dot3(u, w);
                cs = cs > 1.0f ? 1.0f : cs < -1.0f ? -1.0f
                                                   : cs;
                const float sn = sqrtf(1.0f - cs * cs) > 1e-8f ? sqrtf(1.0f - cs * cs) : 1e-8f;
                q[i] = acosf(cs);
                for (int k = 0; k < 3; k++)
                    da[k] = (cs * u[k] - w[k]) / (ru * sn), dc[k] = (cs * w[k] - u[k]) / (rw * sn);
            } else {
                q[i] = dot3(u, c->e) + dot3(w, c->e);
                for (int k = 0; k < 3; k++)
                    da[k] = (c->e[k] - dot3(u, c->e) * u[k]) / ru, dc[k] = (c->e[k] - dot3(w, c->e) * w[k]) / rw;
            }
            if (row)
                put(row, at[0], 1.0f, da), put(row, at[2], 1.0f, dc), put(row, at[1], -1.0f, da), put(row, at[1], -1.0f, dc);
        } else {
            /* Blondel and Karplus form, free of the singularity at 0 and pi */
            float f[3], g[3], h[3], m[3], n[3], nm[3];
            sub3(x + 3 * at[0], x + 3 * at[1], f), sub3(x + 3 * at[1], x + 3 * at[2], g);
            sub3(x + 3 * at[3], x + 3 * at[2], h);
            cross3(f, g, m), cross3(h, g, n), cross3(n, m, nm);
            const float lg = sqrtf(dot3(g, g));
            float mm = dot3(m, m), nn = dot3(n, n);
            q[i] = atan2f(dot3(nm, g) / lg, dot3(m, n));
            mm = mm > 1e-12f ? mm : 1e-12f, nn = nn > 1e-12f ? nn : 1e-12f;
            const float fg = dot3(f, g) / (mm * lg), hg = dot3(h, g) / (nn * lg);
            if (row) {
                put(row, at[0], -lg / mm, m);
                put(row, at[3], lg / nn, n);
                put(row, at[1], lg / mm + fg, m), put(row, at[1], -hg, n);
                put(row, at[2], -fg, m), put(row, at[2], -lg / nn + hg, n);
            }
        }
    }
}

void gdft_ic_dq(const gdft_ic *ic, int nq, const float *qa, const float *qb, float *d) {
    for (int i = 0; i < nq; i++) {
        float v = qa[i] - qb[i];
        if (ic[i].kind == GDFT_IC_TORS)
            v -= 2.0f * PI_F * floorf((v + PI_F) / (2.0f * PI_F));
        d[i] = v;
    }
}

int gdft_ic_stale(const gdft_ic *ic, int nq, const float *x) {
    for (int i = 0; i < nq; i++) {
        if (ic[i].kind != GDFT_IC_ANGLE && ic[i].kind != GDFT_IC_LIN)
            continue;
        const float cs = ang_cos(x, ic[i].at[0], ic[i].at[1], ic[i].at[2]);
        if (ic[i].kind == GDFT_IC_ANGLE ? cs < LIN_COS : cs > REOPEN_COS)
            return 1;
    }
    return 0;
}

float gdft_ic_fc(const gdft_ic *c) {
    if (c->kind == GDFT_IC_BOND)
        return c->weak ? 0.025f : 0.5f;
    if (c->kind == GDFT_IC_TORS)
        return c->weak ? 0.006f : 0.05f;
    return c->weak ? 0.020f : 0.2f;
}
