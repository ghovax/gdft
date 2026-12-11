/* Redundant internal and TRIC (Translation-Rotation-Internal) coordinates. */
#include "ic.h"
#include "../../../include/gdft/gdft_common.h"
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
    return (z > 0 && z < 55 ? ang[z] : 1.4) / GDFT_BOHR_ANG;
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

/* O(N) spatial-hash covalent bond finder: populates union-find parent[] and optional sparse edge list (ea, eb). */
typedef struct {
    int *a, *b;
    char *w;
    int n, cap;
} edge_list_t;

static int edge_push(edge_list_t *el, int a, int b, char w) {
    if (el->n == el->cap) {
        const int cap = el->cap ? 2 * el->cap : 64;
        int *na = realloc(el->a, (size_t)cap * sizeof(int));
        int *nb = realloc(el->b, (size_t)cap * sizeof(int));
        char *nw = realloc(el->w, (size_t)cap * sizeof(char));
        if (!na || !nb || !nw) {
            el->a = na ? na : el->a;
            el->b = nb ? nb : el->b;
            el->w = nw ? nw : el->w;
            return 1;
        }
        el->a = na, el->b = nb, el->w = nw, el->cap = cap;
    }
    el->a[el->n] = a, el->b[el->n] = b, el->w[el->n] = w;
    el->n++;
    return 0;
}

static int ic_find_cov_bonds(int natm, const int *z, const double *x, int *parent, edge_list_t *el) {
    double max_rc = 0.0;
    for (int a = 0; a < natm; a++) {
        const double rc = cov_rad(z[a]);
        if (rc > max_rc)
            max_rc = rc;
    }
    const double cw = 2.0 * BOND_SCL * max_rc + 0.1;
    const double inv_cw = 1.0 / cw;
    int64_t nbuck = 128;
    while (nbuck < 2 * (int64_t)natm && nbuck < (1LL << 26))
        nbuck <<= 1;
    const int64_t mask = nbuck - 1;
    const gdft_mark bm = gdft_arena_mark();
    int *head = gdft_take((size_t)nbuck * sizeof(int));
    int *next = gdft_take((size_t)natm * sizeof(int));
    int64_t *cx = gdft_take((size_t)natm * sizeof(int64_t));
    int64_t *cy = gdft_take((size_t)natm * sizeof(int64_t));
    int64_t *cz = gdft_take((size_t)natm * sizeof(int64_t));
    if (!head || !next || !cx || !cy || !cz) {
        gdft_arena_free(bm);
        return 1;
    }
    for (int64_t h = 0; h < nbuck; h++)
        head[h] = -1;
    for (int a = 0; a < natm; a++) {
        const int64_t gx = (int64_t)floor(x[3 * a + 0] * inv_cw);
        const int64_t gy = (int64_t)floor(x[3 * a + 1] * inv_cw);
        const int64_t gz = (int64_t)floor(x[3 * a + 2] * inv_cw);
        cx[a] = gx, cy[a] = gy, cz[a] = gz;
        const uint64_t h = ((uint64_t)gx * 73856093ULL ^ (uint64_t)gy * 19349663ULL ^ (uint64_t)gz * 83492791ULL) & (uint64_t)mask;
        next[a] = head[h];
        head[h] = a;
    }
    int bad = 0;
    for (int a = 0; !bad && a < natm; a++) {
        const double ra = cov_rad(z[a]);
        for (int64_t dcx = -1; !bad && dcx <= 1; dcx++)
            for (int64_t dcy = -1; !bad && dcy <= 1; dcy++)
                for (int64_t dcz = -1; !bad && dcz <= 1; dcz++) {
                    const int64_t nx = cx[a] + dcx, ny = cy[a] + dcy, nz = cz[a] + dcz;
                    const uint64_t h = ((uint64_t)nx * 73856093ULL ^ (uint64_t)ny * 19349663ULL ^ (uint64_t)nz * 83492791ULL) & (uint64_t)mask;
                    for (int b = head[h]; !bad && b >= 0; b = next[b]) {
                        if (b >= a || cx[b] != nx || cy[b] != ny || cz[b] != nz)
                            continue;
                        double d[3];
                        sub3(x + 3 * a, x + 3 * b, d);
                        if (sqrt(dot3(d, d)) <= BOND_SCL * (ra + cov_rad(z[b]))) {
                            parent[find_root(parent, a)] = find_root(parent, b);
                            if (el && edge_push(el, b, a, 1))
                                bad = 1;
                        }
                    }
                }
    }
    gdft_arena_free(bm);
    return bad;
}

int gdft_tric_init_ref(gdft_tric *tr, int natm, const int *z, const double *x) {
    gdft_tric_free(tr);
    if (!tr || natm <= 0)
        return 0;
    const gdft_mark tm = gdft_arena_mark();
    int *parent = gdft_take((size_t)natm * sizeof(int));
    int *root_id = gdft_take((size_t)natm * sizeof(int));
    if (!parent || !root_id) {
        gdft_arena_free(tm);
        return -1;
    }
    for (int a = 0; a < natm; a++)
        parent[a] = a, root_id[a] = -1;
    if (ic_find_cov_bonds(natm, z, x, parent, NULL)) {
        gdft_arena_free(tm);
        return -1;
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
        gdft_arena_free(tm);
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
    int *cur = gdft_take_zeros((size_t)nfrag * sizeof(int));
    if (!cur) {
        gdft_arena_free(tm);
        gdft_tric_free(tr);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const int f = tr->frag_of[a];
        tr->frag_atoms[tr->frag_off[f] + cur[f]++] = a;
    }
    memcpy(tr->x_ref, x, (size_t)(3 * natm) * sizeof(double));
    gdft_arena_free(tm);
    return nfrag;
}

typedef struct {
    gdft_ic *ic;
    int n, cap;
} iclist_t;

typedef struct {
    int left, right, start, count, comp;
    double bmin[3], bmax[3];
} ic_kd_node;

typedef struct {
    double d2;
    int a, b;
} ic_bridge_cand;

static double ic_box_dist2(const double *p, const double *bmin, const double *bmax) {
    double d2 = 0.0;
    for (int k = 0; k < 3; k++) {
        const double v = p[k];
        if (v < bmin[k]) {
            const double t = bmin[k] - v;
            d2 += t * t;
        } else if (v > bmax[k]) {
            const double t = v - bmax[k];
            d2 += t * t;
        }
    }
    return d2;
}

static int ic_kd_partition(int *perm, int start, int count, int axis, const double *x) {
    int lo = start, hi = start + count - 1;
    const int mid = start + count / 2;
    while (lo < hi) {
        const int piv_idx = perm[(lo + hi) / 2];
        const double piv = x[3 * piv_idx + axis];
        int i = lo, j = hi;
        while (i <= j) {
            while (x[3 * perm[i] + axis] < piv)
                i++;
            while (x[3 * perm[j] + axis] > piv)
                j--;
            if (i <= j) {
                const int tmp = perm[i];
                perm[i] = perm[j];
                perm[j] = tmp;
                i++;
                j--;
            }
        }
        if (mid <= j)
            hi = j;
        else if (mid >= i)
            lo = i;
        else
            break;
    }
    return count / 2;
}

static int ic_kd_build(ic_kd_node *nodes, int *n_nodes, int *perm, int start, int count, const double *x) {
    const int id = (*n_nodes)++;
    ic_kd_node *nd = &nodes[id];
    nd->start = start;
    nd->count = count;
    nd->left = -1;
    nd->right = -1;
    nd->comp = -1;
    const int a0 = perm[start];
    for (int k = 0; k < 3; k++)
        nd->bmin[k] = nd->bmax[k] = x[3 * a0 + k];
    for (int i = 1; i < count; i++) {
        const double *xi = x + 3 * perm[start + i];
        for (int k = 0; k < 3; k++) {
            if (xi[k] < nd->bmin[k])
                nd->bmin[k] = xi[k];
            if (xi[k] > nd->bmax[k])
                nd->bmax[k] = xi[k];
        }
    }
    if (count <= 16)
        return id;
    int axis = 0;
    double span = nd->bmax[0] - nd->bmin[0];
    for (int k = 1; k < 3; k++) {
        const double sp = nd->bmax[k] - nd->bmin[k];
        if (sp > span) {
            span = sp;
            axis = k;
        }
    }
    if (span <= 0.0)
        return id;
    const int left_cnt = ic_kd_partition(perm, start, count, axis, x);
    const int lid = ic_kd_build(nodes, n_nodes, perm, start, left_cnt, x);
    const int rid = ic_kd_build(nodes, n_nodes, perm, start + left_cnt, count - left_cnt, x);
    nodes[id].left = lid;
    nodes[id].right = rid;
    return id;
}

static int ic_kd_sync_comp(ic_kd_node *nodes, int id, const int *perm, int *parent) {
    ic_kd_node *nd = &nodes[id];
    if (nd->left < 0) {
        int c = find_root(parent, perm[nd->start]);
        for (int i = 1; i < nd->count; i++) {
            if (find_root(parent, perm[nd->start + i]) != c) {
                c = -1;
                break;
            }
        }
        nd->comp = c;
        return c;
    }
    const int cl = ic_kd_sync_comp(nodes, nd->left, perm, parent);
    const int cr = ic_kd_sync_comp(nodes, nd->right, perm, parent);
    nd->comp = (cl >= 0 && cl == cr) ? cl : -1;
    return nd->comp;
}

static void ic_kd_nearest_other(const ic_kd_node *nodes, int id, const int *perm, const double *x,
    int *parent, const double *xa, int ca, double *best_d2, int *best_b) {
    const ic_kd_node *nd = &nodes[id];
    if (nd->comp == ca)
        return;
    if (ic_box_dist2(xa, nd->bmin, nd->bmax) >= *best_d2)
        return;
    if (nd->left < 0) {
        for (int i = 0; i < nd->count; i++) {
            const int b = perm[nd->start + i];
            if (find_root(parent, b) == ca)
                continue;
            double d[3];
            sub3(xa, x + 3 * b, d);
            const double d2 = dot3(d, d);
            if (d2 < *best_d2) {
                *best_d2 = d2;
                *best_b = b;
            }
        }
        return;
    }
    const double dl = ic_box_dist2(xa, nodes[nd->left].bmin, nodes[nd->left].bmax);
    const double dr = ic_box_dist2(xa, nodes[nd->right].bmin, nodes[nd->right].bmax);
    if (dl <= dr) {
        if (dl < *best_d2)
            ic_kd_nearest_other(nodes, nd->left, perm, x, parent, xa, ca, best_d2, best_b);
        if (dr < *best_d2)
            ic_kd_nearest_other(nodes, nd->right, perm, x, parent, xa, ca, best_d2, best_b);
    } else {
        if (dr < *best_d2)
            ic_kd_nearest_other(nodes, nd->right, perm, x, parent, xa, ca, best_d2, best_b);
        if (dl < *best_d2)
            ic_kd_nearest_other(nodes, nd->left, perm, x, parent, xa, ca, best_d2, best_b);
    }
}

static int ic_kd_range_comp(const ic_kd_node *nodes, int id, const int *perm, const double *x,
    int *parent, int a, const double *xa, int target_comp, double r2_lim, edge_list_t *el) {
    const ic_kd_node *nd = &nodes[id];
    if (nd->comp >= 0 && find_root(parent, nd->comp) != target_comp)
        return 0;
    if (ic_box_dist2(xa, nd->bmin, nd->bmax) > r2_lim)
        return 0;
    if (nd->left < 0) {
        int bad = 0;
        for (int i = 0; !bad && i < nd->count; i++) {
            const int b = perm[nd->start + i];
            if (find_root(parent, b) != target_comp)
                continue;
            double d[3];
            sub3(xa, x + 3 * b, d);
            if (dot3(d, d) <= r2_lim) {
                const int lo = a < b ? a : b, hi = a < b ? b : a;
                bad |= edge_push(el, lo, hi, 2);
            }
        }
        return bad;
    }
    int bad = ic_kd_range_comp(nodes, nd->left, perm, x, parent, a, xa, target_comp, r2_lim, el);
    if (!bad)
        bad = ic_kd_range_comp(nodes, nd->right, perm, x, parent, a, xa, target_comp, r2_lim, el);
    return bad;
}

static int ic_cand_cmp(const void *pa, const void *pb) {
    const ic_bridge_cand *a = (const ic_bridge_cand *)pa;
    const ic_bridge_cand *b = (const ic_bridge_cand *)pb;
    if (a->d2 < b->d2)
        return -1;
    if (a->d2 > b->d2)
        return 1;
    return (a->a != b->a) ? (a->a - b->a) : (a->b - b->b);
}

static int ic_bridge_frags(int natm, const double *x, int *parent, int nfrag, edge_list_t *el) {
    const gdft_mark bm = gdft_arena_mark();
    int *perm = gdft_take((size_t)natm * sizeof(int));
    ic_kd_node *nodes = gdft_take((size_t)(2 * natm + 1) * sizeof(ic_kd_node));
    int *comp_head = gdft_take((size_t)natm * sizeof(int));
    int *comp_tail = gdft_take((size_t)natm * sizeof(int));
    int *comp_next = gdft_take((size_t)natm * sizeof(int));
    int *comp_sz = gdft_take_zeros((size_t)natm * sizeof(int));
    double *best_d2 = gdft_take((size_t)natm * sizeof(double));
    int *best_a = gdft_take((size_t)natm * sizeof(int));
    int *best_b = gdft_take((size_t)natm * sizeof(int));
    ic_bridge_cand *cands = gdft_take((size_t)natm * sizeof(ic_bridge_cand));
    if (!perm || !nodes || !comp_head || !comp_tail || !comp_next || !comp_sz
        || !best_d2 || !best_a || !best_b || !cands) {
        gdft_arena_free(bm);
        return 1;
    }
    for (int a = 0; a < natm; a++) {
        perm[a] = a;
        comp_head[a] = -1;
        comp_tail[a] = -1;
        comp_next[a] = -1;
    }
    for (int a = 0; a < natm; a++) {
        const int r = find_root(parent, a);
        if (comp_head[r] < 0)
            comp_head[r] = comp_tail[r] = a;
        else {
            comp_next[comp_tail[r]] = a;
            comp_tail[r] = a;
        }
        comp_sz[r]++;
    }
    int n_nodes = 0;
    const int root = ic_kd_build(nodes, &n_nodes, perm, 0, natm, x);
    int rem = nfrag;
    int bad = 0;
    while (!bad && rem > 1) {
        ic_kd_sync_comp(nodes, root, perm, parent);
        for (int a = 0; a < natm; a++) {
            best_d2[a] = 1e30;
            best_a[a] = -1;
            best_b[a] = -1;
        }
        for (int a = 0; a < natm; a++) {
            const int ca = find_root(parent, a);
            double d2 = best_d2[ca];
            int nb = -1;
            ic_kd_nearest_other(nodes, root, perm, x, parent, x + 3 * a, ca, &d2, &nb);
            if (nb >= 0 && d2 < best_d2[ca]) {
                best_d2[ca] = d2;
                best_a[ca] = a;
                best_b[ca] = nb;
            }
        }
        int ncand = 0;
        for (int a = 0; a < natm; a++)
            if (best_a[a] >= 0)
                cands[ncand++] = (ic_bridge_cand) { best_d2[a], best_a[a], best_b[a] };
        if (ncand == 0)
            break;
        qsort(cands, (size_t)ncand, sizeof(ic_bridge_cand), ic_cand_cmp);
        for (int i = 0; !bad && i < ncand && rem > 1; i++) {
            const int fa = find_root(parent, cands[i].a);
            const int fb = find_root(parent, cands[i].b);
            if (fa == fb)
                continue;
            const double r2_lim = JOIN_SCL * JOIN_SCL * cands[i].d2;
            const int src = comp_sz[fa] <= comp_sz[fb] ? fa : fb;
            const int dst = (src == fa) ? fb : fa;
            for (int u = comp_head[src]; !bad && u >= 0; u = comp_next[u])
                bad |= ic_kd_range_comp(nodes, root, perm, x, parent, u, x + 3 * u, dst, r2_lim, el);
            parent[src] = dst;
            comp_next[comp_tail[dst]] = comp_head[src];
            comp_tail[dst] = comp_tail[src];
            comp_sz[dst] += comp_sz[src];
            rem--;
        }
    }
    gdft_arena_free(bm);
    return bad;
}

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
    /* Sparse CSR adjacency built in O(N) time and memory (zero dense adj[natm*natm]). */
    const gdft_mark im = gdft_arena_mark();
    int *parent = gdft_take((size_t)natm * sizeof(int));
    iclist_t l = { NULL, 0, 0 };
    edge_list_t el = { NULL, NULL, NULL, 0, 0 };
    int bad = !parent;
    for (int a = 0; !bad && a < natm; a++)
        parent[a] = a;
    if (!bad)
        bad |= ic_find_cov_bonds(natm, z, x, parent, &el);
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
    } else if (!bad && nfrag > 1) {
        bad |= ic_bridge_frags(natm, x, parent, nfrag, &el);
    }
    /* Build symmetric CSR adjacency (adj_off, adj_nbr, adj_w) from edge list in O(N + E) */
    int *adj_off = !bad ? gdft_take_zeros((size_t)(natm + 1) * sizeof(int)) : NULL;
    int *adj_nbr = !bad ? gdft_take((size_t)(el.n > 0 ? 2 * el.n : 1) * sizeof(int)) : NULL;
    char *adj_w = !bad ? gdft_take((size_t)(el.n > 0 ? 2 * el.n : 1) * sizeof(char)) : NULL;
    int *adj_cur = !bad ? gdft_take_zeros((size_t)natm * sizeof(int)) : NULL;
    if (!bad && (!adj_off || !adj_nbr || !adj_w || !adj_cur))
        bad = 1;
    if (!bad) {
        for (int e = 0; e < el.n; e++) {
            adj_off[el.a[e] + 1]++;
            adj_off[el.b[e] + 1]++;
        }
        for (int a = 0; a < natm; a++)
            adj_off[a + 1] += adj_off[a];
        for (int e = 0; e < el.n; e++) {
            const int a = el.a[e], b = el.b[e];
            const char w = el.w[e];
            const int pa = adj_off[a] + adj_cur[a]++;
            const int pb = adj_off[b] + adj_cur[b]++;
            adj_nbr[pa] = b, adj_w[pa] = w;
            adj_nbr[pb] = a, adj_w[pb] = w;
        }
    }
    /* Bonds: O(E) */
    for (int e = 0; !bad && e < el.n; e++)
        bad |= push(&l, GDFT_IC_BOND, el.a[e], el.b[e], 0, 0, el.w[e] == 2, NULL);
    /* Angles & linear bends: O(N * deg^2) = O(N) */
    for (int v = 0; !bad && v < natm; v++) {
        const int p0 = adj_off[v], p1 = adj_off[v + 1], cnt = p1 - p0;
        double sum = 0.0;
        for (int p = p0; p < p1; p++)
            for (int q = p + 1; q < p1; q++) {
                const int a = adj_nbr[p], c = adj_nbr[q];
                const int weak = (adj_w[p] == 2 || adj_w[q] == 2);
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
        if (cnt == 3 && sum > PLAN_SUM && fabs(ang_cos(x, adj_nbr[p0], adj_nbr[p0 + 1], adj_nbr[p0 + 2])) < 0.99)
            bad |= push(&l, GDFT_IC_TORS, v, adj_nbr[p0], adj_nbr[p0 + 1], adj_nbr[p0 + 2], 0, NULL);
    }
    /* Torsions: O(E * deg^2) = O(N) */
    for (int e = 0; !bad && e < el.n; e++) {
        const int b = el.a[e], c = el.b[e];
        const char w_bc = el.w[e];
        for (int pa = adj_off[b]; pa < adj_off[b + 1]; pa++) {
            const int a = adj_nbr[pa];
            if (a == c)
                continue;
            const double c1 = ang_cos(x, a, b, c);
            if (sqrt(1.0 - c1 * c1) < SIN_MIN)
                continue;
            for (int pd = adj_off[c]; pd < adj_off[c + 1]; pd++) {
                const int d = adj_nbr[pd];
                if (d == b || d == a)
                    continue;
                const double c2 = ang_cos(x, b, c, d);
                if (sqrt(1.0 - c2 * c2) < SIN_MIN)
                    continue;
                const int weak = (adj_w[pa] == 2 || w_bc == 2 || adj_w[pd] == 2);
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
    free(el.a), free(el.b), free(el.w);
    gdft_arena_free(im);
    if (bad) {
        free(l.ic);
        if (tr)
            gdft_tric_free(tr);
        return 0;
    }
    *out = l.ic;
    return l.n;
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

/* Fischer-Almlof (1992) element-and-distance diagonal model Hessian in atomic units. */
static double ic_fc_default(const gdft_ic *c) {
    if (c->kind == OPT_IC_TRANS)
        return 0.05;
    if (c->kind == OPT_IC_ROT)
        return 0.05;
    if (c->weak)
        return c->kind == GDFT_IC_BOND ? 0.05 : 0.02;
    return c->kind == GDFT_IC_BOND ? 0.5 : (c->kind == GDFT_IC_TORS ? 0.1 : 0.2);
}

double gdft_ic_fc_geom(const gdft_ic *c, const int *z, const double *x) {
    if (!c || !z || !x || c->weak || c->kind == OPT_IC_TRANS || c->kind == OPT_IC_ROT)
        return ic_fc_default(c);
    if (c->kind == GDFT_IC_BOND) {
        const int a = c->at[0], b = c->at[1];
        double d[3];
        sub3(x + 3 * a, x + 3 * b, d);
        const double r = sqrt(dot3(d, d));
        const double rc = cov_rad(z[a]) + cov_rad(z[b]);
        double k = 0.3601 * exp(-1.944 * (r - rc));
        if (k < 0.05) k = 0.05;
        if (k > 1.2) k = 1.2;
        return k;
    }
    if (c->kind == GDFT_IC_TORS) {
        const int b = c->at[1], d = c->at[2];
        double dv[3];
        sub3(x + 3 * b, x + 3 * d, dv);
        const double r = sqrt(dot3(dv, dv));
        const double rc = cov_rad(z[b]) + cov_rad(z[d]);
        double k = 0.0015 + 0.035 * exp(-2.85 * (r - rc));
        if (k < 0.008) k = 0.008;
        if (k > 0.15) k = 0.15;
        return k;
    }
    /* GDFT_IC_ANGLE or GDFT_IC_LIN */
    const int a = c->at[0], v = c->at[1], b = c->at[2];
    double d1[3], d2[3];
    sub3(x + 3 * a, x + 3 * v, d1);
    sub3(x + 3 * b, x + 3 * v, d2);
    const double r1 = sqrt(dot3(d1, d1)), r2 = sqrt(dot3(d2, d2));
    const double rc1 = cov_rad(z[a]) + cov_rad(z[v]);
    const double rc2 = cov_rad(z[b]) + cov_rad(z[v]);
    double k = 0.089 + 0.11 / pow(rc1 * rc2, 0.42) * exp(-0.44 * (r1 + r2 - rc1 - rc2));
    if (k < 0.04) k = 0.04;
    if (k > 0.5) k = 0.5;
    return k;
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
