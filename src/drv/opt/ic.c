/* Redundant internal and TRIC (Translation-Rotation-Internal) coordinates. */
#include "ic.h"
#include "../../../include/gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_geom.h"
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
static const double TRIC_ROT_STALE = 1.05; /* refresh TRIC reference frame above ~60 degrees */

/* covalent radii in angstrom up to xenon: Cordero et al., Dalton Trans. 2008, 2832 */
static double cov_rad(int z) {
    static const double ang[55] = {
        0.7, 0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57, 0.58,
        1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03, 1.76, 1.70,
        1.60, 1.53, 1.39, 1.50, 1.42, 1.38, 1.24, 1.32, 1.22, 1.22, 1.20,
        1.19, 1.20, 1.20, 1.16, 2.20, 1.95, 1.90, 1.75, 1.64, 1.54, 1.47,
        1.46, 1.42, 1.39, 1.45, 1.44, 1.42, 1.39, 1.39, 1.38, 1.39, 1.40,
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
    return d > 1.0 ? 1.0 : d < -1.0 ? -1.0 : d;
}

static int find_root(int *parent, int a) {
    while (parent[a] != a)
        a = parent[a] = parent[parent[a]];
    return a;
}

void gdft_tric_free(gdft_tric *tr) {
    if (!tr)
        return;
    free(tr->frag_of), free(tr->frag_size), free(tr->frag_off), free(tr->frag_atoms), free(tr->x_ref);
    memset(tr, 0, sizeof(*tr));
}

int gdft_tric_init_ref(gdft_tric *tr, int natm, const int *z, const double *x) {
    gdft_tric_free(tr);
    if (!tr || natm <= 0)
        return 0;
    int *parent = malloc((size_t)natm * sizeof(int));
    int *root_id = malloc((size_t)natm * sizeof(int));
    if (!parent || !root_id) {
        free(parent), free(root_id);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        parent[a] = a, root_id[a] = -1;
    for (int a = 0; a < natm; a++)
        for (int b = 0; b < a; b++) {
            double d[3];
            sub3(x + 3 * a, x + 3 * b, d);
            if (sqrt(dot3(d, d)) <= BOND_SCL * (cov_rad(z[a]) + cov_rad(z[b])))
                parent[find_root(parent, a)] = find_root(parent, b);
        }
    int nfrag = 0;
    for (int a = 0; a < natm; a++) {
        const int r = find_root(parent, a);
        if (root_id[r] < 0)
            root_id[r] = nfrag++;
    }
    tr->nfrag = nfrag;
    tr->natm = natm;
    tr->frag_of = malloc((size_t)natm * sizeof(int));
    tr->frag_size = calloc((size_t)nfrag, sizeof(int));
    tr->frag_off = calloc((size_t)(nfrag + 1), sizeof(int));
    tr->frag_atoms = malloc((size_t)natm * sizeof(int));
    tr->x_ref = malloc((size_t)(3 * natm) * sizeof(double));
    if (!tr->frag_of || !tr->frag_size || !tr->frag_off || !tr->frag_atoms || !tr->x_ref) {
        free(parent), free(root_id);
        gdft_tric_free(tr);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const int f = root_id[find_root(parent, a)];
        tr->frag_of[a] = f;
        tr->frag_size[f]++;
    }
    for (int f = 0; f < nfrag; f++)
        tr->frag_off[f + 1] = tr->frag_off[f] + tr->frag_size[f];
    int *cur = calloc((size_t)nfrag, sizeof(int));
    if (!cur) {
        free(parent), free(root_id);
        gdft_tric_free(tr);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const int f = tr->frag_of[a];
        tr->frag_atoms[tr->frag_off[f] + cur[f]++] = a;
    }
    memcpy(tr->x_ref, x, (size_t)(3 * natm) * sizeof(double));
    free(cur), free(parent), free(root_id);
    return nfrag;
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

int gdft_ic_init_tric(int natm, const int *z, const double *x, gdft_ic **out, gdft_tric *tr) {
    *out = NULL;
    if (tr)
        gdft_tric_free(tr);
    /* adj: 0 unbonded, 1 covalent, 2 joins fragments (only when tr is null) */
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
    int nfrag = 0;
    if (!bad) {
        for (int a = 0; a < natm; a++)
            if (find_root(parent, a) == a)
                nfrag++;
    }
    const int use_tric = (!bad && tr != NULL && nfrag > 1);
    if (use_tric) {
        if (gdft_tric_init_ref(tr, natm, z, x) < 0)
            bad = 1;
    } else {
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
                    const int weak = adj[a * natm + b] == 2 || adj[b * natm + c] == 2 || adj[d * natm + c] == 2;
                    bad |= push(&l, GDFT_IC_TORS, a, b, c, d, weak, NULL);
                }
            }
        }
    if (use_tric && !bad) {
        for (int f = 0; f < tr->nfrag; f++) {
            for (int c = 0; c < 3; c++)
                bad |= push(&l, OPT_IC_TRANS, f, c, 0, 0, 1, NULL);
            if (tr->frag_size[f] >= 2) {
                for (int c = 0; c < 3; c++)
                    bad |= push(&l, OPT_IC_ROT, f, c, 0, 0, 1, NULL);
            }
        }
    }
    free(adj), free(parent), free(nbr);
    if (bad) {
        free(l.ic);
        if (tr)
            gdft_tric_free(tr);
        return 0;
    }
    *out = l.ic;
    return l.n;
}

int gdft_ic_init(int natm, const int *z, const double *x, gdft_ic **out) {
    return gdft_ic_init_tric(natm, z, x, out, NULL);
}

static void add3(double *row, int at, const double *v, double scale) {
    for (int k = 0; k < 3; k++)
        row[3 * at + k] += scale * v[k];
}

void gdft_ic_bmat_tric(const gdft_ic *ic, const gdft_tric *tr, int nq, int natm, const double *x, double *q, double *b) {
    const int dof = 3 * natm;
    if (b)
        memset(b, 0, (size_t)nq * (size_t)dof * sizeof(double));
    const gdft_mark amark = gdft_arena_mark();
    double *rot_vals = NULL, *rot_jac = NULL;
    int rot_frag = -1, rot_nf = 0;
    double *fx_ref = NULL, *fx_cur = NULL;
    if (tr && tr->nfrag > 1) {
        fx_ref = gdft_take((size_t)dof * sizeof(double));
        fx_cur = gdft_take((size_t)dof * sizeof(double));
        rot_vals = gdft_take(3 * sizeof(double));
        if (b)
            rot_jac = gdft_take((size_t)(3 * dof) * sizeof(double));
    }
    for (int p = 0; p < nq; p++) {
        const gdft_ic *c = &ic[p];
        double *row = b ? b + (size_t)p * (size_t)dof : NULL;
        if (c->kind == GDFT_IC_BOND) {
            double u[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            q[p] = unit3(u);
            if (row)
                add3(row, c->at[0], u, 1.0), add3(row, c->at[1], u, -1.0);
        } else if (c->kind == GDFT_IC_ANGLE) {
            double u[3], v[3], gu[3], gv[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            sub3(x + 3 * c->at[2], x + 3 * c->at[1], v);
            const double ru = unit3(u), rv = unit3(v);
            double cs = dot3(u, v);
            cs = cs > 1.0 ? 1.0 : cs < -1.0 ? -1.0 : cs;
            const double sn = sqrt(1.0 - cs * cs);
            q[p] = acos(cs);
            if (!row || sn < 1e-6)
                continue;
            for (int k = 0; k < 3; k++) {
                gu[k] = (cs * u[k] - v[k]) / (ru * sn);
                gv[k] = (cs * v[k] - u[k]) / (rv * sn);
            }
            add3(row, c->at[0], gu, 1.0), add3(row, c->at[2], gv, 1.0);
            add3(row, c->at[1], gu, -1.0), add3(row, c->at[1], gv, -1.0);
        } else if (c->kind == GDFT_IC_LIN) {
            /* Wilson linear bend: e . (u + v) where u and v are unit vectors from the vertex */
            double u[3], v[3], gu[3], gv[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            sub3(x + 3 * c->at[2], x + 3 * c->at[1], v);
            const double ru = unit3(u), rv = unit3(v);
            const double eu = dot3(c->e, u), ev = dot3(c->e, v);
            q[p] = eu + ev;
            if (!row)
                continue;
            for (int k = 0; k < 3; k++) {
                gu[k] = (c->e[k] - eu * u[k]) / ru;
                gv[k] = (c->e[k] - ev * v[k]) / rv;
            }
            add3(row, c->at[0], gu, 1.0), add3(row, c->at[2], gv, 1.0);
            add3(row, c->at[1], gu, -1.0), add3(row, c->at[1], gv, -1.0);
        } else if (c->kind == GDFT_IC_TORS) {
            /* Blondel & Karplus, J. Comput. Chem. 1996, 17, 1132: singularity-free torsion derivative */
            double f[3], g[3], h[3], m[3], n[3], nm[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], f);
            sub3(x + 3 * c->at[1], x + 3 * c->at[2], g);
            sub3(x + 3 * c->at[3], x + 3 * c->at[2], h);
            cross3(f, g, m), cross3(h, g, n), cross3(n, m, nm);
            const double lg = sqrt(dot3(g, g));
            double mm = dot3(m, m), nn = dot3(n, n);
            q[p] = atan2(dot3(nm, g) / (lg > 0.0 ? lg : 1.0), dot3(m, n));
            mm = mm > 1e-12 ? mm : 1e-12, nn = nn > 1e-12 ? nn : 1e-12;
            const double fg = dot3(f, g) / (mm * lg), hg = dot3(h, g) / (nn * lg);
            if (row && lg > 1e-12) {
                add3(row, c->at[0], m, -lg / mm);
                add3(row, c->at[3], n, lg / nn);
                add3(row, c->at[1], m, lg / mm + fg), add3(row, c->at[1], n, -hg);
                add3(row, c->at[2], m, -fg), add3(row, c->at[2], n, -lg / nn + hg);
            }
        } else if (c->kind == OPT_IC_TRANS && tr && c->at[0] < tr->nfrag) {
            const int f = c->at[0], comp = c->at[1];
            const int off = tr->frag_off[f], nf = tr->frag_size[f];
            const double inv = 1.0 / (double)nf;
            double sum = 0.0;
            for (int i = 0; i < nf; i++) {
                const int at = tr->frag_atoms[off + i];
                sum += x[3 * at + comp];
                if (row)
                    row[3 * at + comp] = inv;
            }
            q[p] = sum * inv;
        } else if (c->kind == OPT_IC_ROT && tr && c->at[0] < tr->nfrag) {
            const int f = c->at[0], comp = c->at[1];
            const int off = tr->frag_off[f], nf = tr->frag_size[f];
            if (f != rot_frag) {
                for (int i = 0; i < nf; i++) {
                    const int at = tr->frag_atoms[off + i];
                    for (int k = 0; k < 3; k++) {
                        fx_ref[3 * i + k] = tr->x_ref[3 * at + k];
                        fx_cur[3 * i + k] = x[3 * at + k];
                    }
                }
                gdft_geom_tric_rot(nf, fx_ref, fx_cur, rot_vals, b ? rot_jac : NULL);
                rot_frag = f;
                rot_nf = nf;
            }
            q[p] = rot_vals[comp];
            if (row && rot_jac) {
                const double *jrow = rot_jac + (size_t)comp * (size_t)(3 * rot_nf);
                for (int i = 0; i < rot_nf; i++) {
                    const int at = tr->frag_atoms[off + i];
                    for (int k = 0; k < 3; k++)
                        row[3 * at + k] = jrow[3 * i + k];
                }
            }
        }
    }
    gdft_arena_free(amark);
}

void gdft_ic_bmat(const gdft_ic *ic, int nq, int natm, const double *x, double *q, double *b) {
    gdft_ic_bmat_tric(ic, NULL, nq, natm, x, q, b);
}

void gdft_ic_dq(const gdft_ic *ic, int nq, const double *qa, const double *qb, double *d) {
    for (int i = 0; i < nq; i++) {
        double v = qa[i] - qb[i];
        if (ic[i].kind == GDFT_IC_TORS) {
            while (v > PI_F)
                v -= 2.0 * PI_F;
            while (v <= -PI_F)
                v += 2.0 * PI_F;
        }
        d[i] = v;
    }
}

int gdft_ic_stale_tric(const gdft_ic *ic, const gdft_tric *tr, int nq, const double *x) {
    for (int i = 0; i < nq; i++) {
        if (ic[i].kind == GDFT_IC_ANGLE && ang_cos(x, ic[i].at[0], ic[i].at[1], ic[i].at[2]) <= LIN_COS)
            return 1;
        if (ic[i].kind == GDFT_IC_LIN && ang_cos(x, ic[i].at[0], ic[i].at[1], ic[i].at[2]) > REOPEN_COS)
            return 1;
    }
    if (tr && tr->nfrag > 1) {
        const gdft_mark amark = gdft_arena_mark();
        double *fx_ref = gdft_take((size_t)(3 * tr->natm) * sizeof(double));
        double *fx_cur = gdft_take((size_t)(3 * tr->natm) * sizeof(double));
        int stale = 0;
        for (int f = 0; f < tr->nfrag && !stale; f++) {
            const int nf = tr->frag_size[f], off = tr->frag_off[f];
            if (nf < 2)
                continue;
            for (int i = 0; i < nf; i++) {
                const int at = tr->frag_atoms[off + i];
                for (int k = 0; k < 3; k++) {
                    fx_ref[3 * i + k] = tr->x_ref[3 * at + k];
                    fx_cur[3 * i + k] = x[3 * at + k];
                }
            }
            double rv[3];
            const double rf = gdft_geom_tric_rot(nf, fx_ref, fx_cur, rv, NULL);
            if (rf > 1e-8) {
                const double ang = sqrt(rv[0] * rv[0] + rv[1] * rv[1] + rv[2] * rv[2]) / rf;
                if (ang > TRIC_ROT_STALE)
                    stale = 1;
            }
        }
        gdft_arena_free(amark);
        if (stale)
            return 1;
    }
    return 0;
}

int gdft_ic_stale(const gdft_ic *ic, int nq, const double *x) {
    return gdft_ic_stale_tric(ic, NULL, nq, x);
}

double gdft_ic_fc(const gdft_ic *c) {
    if (c->kind == OPT_IC_TRANS || c->kind == OPT_IC_ROT)
        return 0.05;
    if (c->kind == GDFT_IC_BOND)
        return c->weak ? 0.025 : 0.5;
    if (c->kind == GDFT_IC_TORS)
        return c->weak ? 0.006 : 0.05;
    return c->weak ? 0.020 : 0.2;
}

/* Sparse CSR Wilson B-matrix for TRIC / redundant internals in O(N) memory and time. */
int gdft_ic_bmat_tric_csr(const gdft_ic *ic, const gdft_tric *tr, int nq, int natm, const double *x, double *q,
    gdft_csr *B_csr) {
    if (!ic || !x || !q || !B_csr || nq <= 0 || natm <= 0)
        return -1;
    memset(B_csr, 0, sizeof(*B_csr));
    B_csr->nrows = nq;
    B_csr->ncols = 3 * natm;
    int64_t cap = 0;
    for (int p = 0; p < nq; p++) {
        const gdft_ic *c = ic + p;
        if (c->kind == OPT_IC_TRANS && tr && c->at[0] < tr->nfrag)
            cap += tr->frag_size[c->at[0]];
        else if (c->kind == OPT_IC_ROT && tr && c->at[0] < tr->nfrag)
            cap += 3 * tr->frag_size[c->at[0]];
        else
            cap += 12;
    }
    B_csr->row_ptr = malloc((size_t)(nq + 1) * sizeof(int64_t));
    B_csr->col_idx = malloc((size_t)(cap + 1) * sizeof(int32_t));
    B_csr->val = malloc((size_t)(cap + 1) * sizeof(double));
    if (!B_csr->row_ptr || !B_csr->col_idx || !B_csr->val) {
        gdft_csr_free(B_csr);
        return -1;
    }
    const gdft_mark amark = gdft_arena_mark();
    double *fx_ref = NULL, *fx_cur = NULL, *rot_jac = NULL;
    double rot_vals[3] = { 0 };
    int rot_frag = -1, rot_nf = 0, max_nf = 0;
    if (tr && tr->nfrag > 0) {
        for (int f = 0; f < tr->nfrag; f++)
            if (tr->frag_size[f] > max_nf)
                max_nf = tr->frag_size[f];
        if (max_nf > 0) {
            fx_ref = gdft_take((size_t)(3 * max_nf) * sizeof(double));
            fx_cur = gdft_take((size_t)(3 * max_nf) * sizeof(double));
            rot_jac = gdft_take((size_t)(9 * max_nf) * sizeof(double));
        }
    }
    int64_t nnz = 0;
    for (int p = 0; p < nq; p++) {
        B_csr->row_ptr[p] = nnz;
        const gdft_ic *c = ic + p;
        if (c->kind == GDFT_IC_BOND) {
            double u[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            q[p] = unit3(u);
            for (int k = 0; k < 3; k++) {
                B_csr->col_idx[nnz] = 3 * c->at[0] + k;
                B_csr->val[nnz++] = u[k];
                B_csr->col_idx[nnz] = 3 * c->at[1] + k;
                B_csr->val[nnz++] = -u[k];
            }
        } else if (c->kind == GDFT_IC_ANGLE) {
            double u[3], v[3], gu[3], gv[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            sub3(x + 3 * c->at[2], x + 3 * c->at[1], v);
            const double ru = unit3(u), rv = unit3(v);
            const double cs = fmax(-1.0, fmin(1.0, dot3(u, v)));
            const double sn = sqrt(1.0 - cs * cs);
            q[p] = acos(cs);
            if (sn >= 1e-6) {
                for (int k = 0; k < 3; k++) {
                    gu[k] = (cs * u[k] - v[k]) / (ru * sn);
                    gv[k] = (cs * v[k] - u[k]) / (rv * sn);
                    B_csr->col_idx[nnz] = 3 * c->at[0] + k;
                    B_csr->val[nnz++] = gu[k];
                    B_csr->col_idx[nnz] = 3 * c->at[2] + k;
                    B_csr->val[nnz++] = gv[k];
                    B_csr->col_idx[nnz] = 3 * c->at[1] + k;
                    B_csr->val[nnz++] = -(gu[k] + gv[k]);
                }
            }
        } else if (c->kind == GDFT_IC_LIN) {
            double u[3], v[3], gu[3], gv[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], u);
            sub3(x + 3 * c->at[2], x + 3 * c->at[1], v);
            const double ru = unit3(u), rv = unit3(v);
            const double eu = dot3(c->e, u), ev = dot3(c->e, v);
            q[p] = eu + ev;
            for (int k = 0; k < 3; k++) {
                gu[k] = (c->e[k] - eu * u[k]) / ru;
                gv[k] = (c->e[k] - ev * v[k]) / rv;
                B_csr->col_idx[nnz] = 3 * c->at[0] + k;
                B_csr->val[nnz++] = gu[k];
                B_csr->col_idx[nnz] = 3 * c->at[2] + k;
                B_csr->val[nnz++] = gv[k];
                B_csr->col_idx[nnz] = 3 * c->at[1] + k;
                B_csr->val[nnz++] = -(gu[k] + gv[k]);
            }
        } else if (c->kind == GDFT_IC_TORS) {
            double f[3], g[3], h[3], m[3], n[3], nm[3];
            sub3(x + 3 * c->at[0], x + 3 * c->at[1], f);
            sub3(x + 3 * c->at[1], x + 3 * c->at[2], g);
            sub3(x + 3 * c->at[3], x + 3 * c->at[2], h);
            cross3(f, g, m), cross3(h, g, n), cross3(n, m, nm);
            const double lg = sqrt(dot3(g, g));
            double mm = dot3(m, m), nn = dot3(n, n);
            q[p] = atan2(dot3(nm, g) / (lg > 0.0 ? lg : 1.0), dot3(m, n));
            mm = mm > 1e-12 ? mm : 1e-12, nn = nn > 1e-12 ? nn : 1e-12;
            const double fg = dot3(f, g) / (mm * lg), hg = dot3(h, g) / (nn * lg);
            if (lg > 1e-12) {
                for (int k = 0; k < 3; k++) {
                    B_csr->col_idx[nnz] = 3 * c->at[0] + k;
                    B_csr->val[nnz++] = (-lg / mm) * m[k];
                    B_csr->col_idx[nnz] = 3 * c->at[3] + k;
                    B_csr->val[nnz++] = (lg / nn) * n[k];
                    B_csr->col_idx[nnz] = 3 * c->at[1] + k;
                    B_csr->val[nnz++] = (lg / mm + fg) * m[k] - hg * n[k];
                    B_csr->col_idx[nnz] = 3 * c->at[2] + k;
                    B_csr->val[nnz++] = -fg * m[k] + (-lg / nn + hg) * n[k];
                }
            }
        } else if (c->kind == OPT_IC_TRANS && tr && c->at[0] < tr->nfrag) {
            const int f = c->at[0], comp = c->at[1];
            const int off = tr->frag_off[f], nf = tr->frag_size[f];
            const double inv = 1.0 / (double)nf;
            double sum = 0.0;
            for (int i = 0; i < nf; i++) {
                const int at = tr->frag_atoms[off + i];
                sum += x[3 * at + comp];
                B_csr->col_idx[nnz] = 3 * at + comp;
                B_csr->val[nnz++] = inv;
            }
            q[p] = sum * inv;
        } else if (c->kind == OPT_IC_ROT && tr && c->at[0] < tr->nfrag) {
            const int f = c->at[0], comp = c->at[1];
            const int off = tr->frag_off[f], nf = tr->frag_size[f];
            if (f != rot_frag) {
                for (int i = 0; i < nf; i++) {
                    const int at = tr->frag_atoms[off + i];
                    for (int k = 0; k < 3; k++) {
                        fx_ref[3 * i + k] = tr->x_ref[3 * at + k];
                        fx_cur[3 * i + k] = x[3 * at + k];
                    }
                }
                gdft_geom_tric_rot(nf, fx_ref, fx_cur, rot_vals, rot_jac);
                rot_frag = f;
                rot_nf = nf;
            }
            q[p] = rot_vals[comp];
            if (rot_jac) {
                const double *jrow = rot_jac + (size_t)comp * (size_t)(3 * rot_nf);
                for (int i = 0; i < rot_nf; i++) {
                    const int at = tr->frag_atoms[off + i];
                    for (int k = 0; k < 3; k++) {
                        B_csr->col_idx[nnz] = 3 * at + k;
                        B_csr->val[nnz++] = jrow[3 * i + k];
                    }
                }
            }
        }
    }
    B_csr->row_ptr[nq] = nnz;
    B_csr->nnz = nnz;
    gdft_arena_free(amark);
    return 0;
}
