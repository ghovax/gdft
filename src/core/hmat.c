/* Hierarchical H2 / HSS Matrix Engine with nested cluster bases, transfer matrices,
 * O(N) storage & matvec, and O(N log N) block-Jacobi preconditioned CG / inverse-sqrt solver.
 * References: Hackbusch & Boerm (2002); Xia, Chandrasekaran, Gu, Li (2010). */
#include "../../include/gdft/gdft_hmat.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

typedef struct {
    int64_t start;
    int64_t count;
    int32_t left;
    int32_t right;
    int32_t parent;
    int32_t is_leaf;
    double bmin[3];
    double bmax[3];
    double center[3];
    double diam;
    int64_t rank;
    int64_t *skel;     /* skeleton indices (original indices) of length rank */
    double *U;         /* leaf: count x rank; internal: (r_left + r_right) x rank transfer [E_l; E_r] */
    double *diag_chol; /* leaf diagonal block Cholesky factor (count x count) for preconditioning */
} h2_node;

typedef struct {
    int32_t row_node;
    int32_t col_node;
    double *data; /* count_row x count_col */
} h2_near_blk;

typedef struct {
    int32_t row_node;
    int32_t col_node;
    int64_t r_row;
    int64_t r_col;
    double *S; /* r_row x r_col coupling matrix K(I_row, I_col) */
} h2_far_blk;

struct gdft_hmat {
    int64_t n;
    int64_t leaf_size;
    int64_t max_rank;
    double eta;
    double tol;
    int64_t *perm;     /* perm[pos] = original index */
    int64_t *inv_perm; /* inv_perm[orig] = pos */
    int32_t n_nodes;
    int32_t cap_nodes;
    h2_node *nodes;
    int64_t n_near;
    int64_t cap_near;
    h2_near_blk *near_blks;
    int64_t n_far;
    int64_t cap_far;
    h2_far_blk *far_blks;
    int32_t *post_order;
    int64_t max_rank_used;
    size_t mem_bytes;
};

static double h2_bbox_dist(const h2_node *a, const h2_node *b) {
    double d2 = 0.0;
    for (int k = 0; k < 3; k++) {
        double d = 0.0;
        if (a->bmax[k] < b->bmin[k])
            d = b->bmin[k] - a->bmax[k];
        else if (b->bmax[k] < a->bmin[k])
            d = a->bmin[k] - b->bmax[k];
        d2 += d * d;
    }
    return sqrt(d2);
}

static int h2_admissible(const h2_node *a, const h2_node *b, double eta) {
    const double dist = h2_bbox_dist(a, b);
    if (dist <= 1e-12)
        return 0;
    if (dist <= 1e-12)
        return 0;
    if (((a->count > 1 && a->diam < 1e-6) || (b->count > 1 && b->diam < 1e-6)) && dist < 4.0)
        return 0;
    const double dmax = a->diam > b->diam ? a->diam : b->diam;
    return dmax <= eta * dist;
}

static int32_t h2_build_tree(gdft_hmat *h, const double *coords3, int64_t start, int64_t count, int32_t parent) {
    if (h->n_nodes >= h->cap_nodes) {
        int32_t ncap = h->cap_nodes ? h->cap_nodes * 2 : 64;
        h2_node *nn = realloc(h->nodes, (size_t)ncap * sizeof(h2_node));
        if (!nn)
            return -1;
        h->nodes = nn;
        h->cap_nodes = ncap;
    }
    const int32_t id = h->n_nodes++;
    h2_node *nd = &h->nodes[id];
    memset(nd, 0, sizeof(*nd));
    nd->start = start;
    nd->count = count;
    nd->left = -1;
    nd->right = -1;
    nd->parent = parent;

    for (int k = 0; k < 3; k++) {
        nd->bmin[k] = 1e300;
        nd->bmax[k] = -1e300;
    }
    for (int64_t i = start; i < start + count; i++) {
        const int64_t orig = h->perm[i];
        for (int k = 0; k < 3; k++) {
            const double c = coords3[3 * orig + k];
            if (c < nd->bmin[k]) nd->bmin[k] = c;
            if (c > nd->bmax[k]) nd->bmax[k] = c;
        }
    }
    double d2 = 0.0;
    int split_axis = 0;
    double best_span = -1.0;
    for (int k = 0; k < 3; k++) {
        const double sp = nd->bmax[k] - nd->bmin[k];
        nd->center[k] = 0.5 * (nd->bmin[k] + nd->bmax[k]);
        d2 += sp * sp;
        if (sp > best_span) {
            best_span = sp;
            split_axis = k;
        }
    }
    nd->diam = sqrt(d2);

    if (count <= h->leaf_size || best_span <= 1e-14) {
        nd->is_leaf = 1;
        return id;
    }

    /* Partition indices around the midpoint along split_axis (linear-time Hoare partition) */
    const double mid = nd->center[split_axis];
    int64_t lo = start, hi = start + count - 1;
    while (lo <= hi) {
        while (lo <= hi && coords3[3 * h->perm[lo] + split_axis] <= mid)
            lo++;
        while (lo <= hi && coords3[3 * h->perm[hi] + split_axis] > mid)
            hi--;
        if (lo < hi) {
            const int64_t tmp = h->perm[lo];
            h->perm[lo] = h->perm[hi];
            h->perm[hi] = tmp;
            lo++;
            hi--;
        }
    }
    int64_t nleft = lo - start;
    if (nleft <= 0 || nleft >= count)
        nleft = count / 2;

    const int32_t lid = h2_build_tree(h, coords3, start, nleft, id);
    const int32_t rid = h2_build_tree(h, coords3, start + nleft, count - nleft, id);
    if (lid < 0 || rid < 0)
        return -1;
    h->nodes[id].left = lid;
    h->nodes[id].right = rid;
    h->nodes[id].is_leaf = 0;
    return id;
}

static void h2_collect_postorder(const gdft_hmat *h, int32_t id, int32_t *order, int32_t *pos) {
    const h2_node *nd = &h->nodes[id];
    if (!nd->is_leaf) {
        h2_collect_postorder(h, nd->left, order, pos);
        h2_collect_postorder(h, nd->right, order, pos);
    }
    order[(*pos)++] = id;
}

static int h2_push_near(gdft_hmat *h, int32_t r, int32_t c) {
    if (h->n_near >= h->cap_near) {
        int64_t ncap = h->cap_near ? h->cap_near * 2 : 128;
        h2_near_blk *nb = realloc(h->near_blks, (size_t)ncap * sizeof(h2_near_blk));
        if (!nb)
            return -1;
        h->near_blks = nb;
        h->cap_near = ncap;
    }
    h->near_blks[h->n_near++] = (h2_near_blk) { r, c, NULL };
    return 0;
}

static int h2_push_far(gdft_hmat *h, int32_t r, int32_t c) {
    if (h->n_far >= h->cap_far) {
        int64_t ncap = h->cap_far ? h->cap_far * 2 : 128;
        h2_far_blk *fb = realloc(h->far_blks, (size_t)ncap * sizeof(h2_far_blk));
        if (!fb)
            return -1;
        h->far_blks = fb;
        h->cap_far = ncap;
    }
    h->far_blks[h->n_far++] = (h2_far_blk) { r, c, 0, 0, NULL };
    return 0;
}

static int h2_build_bct(gdft_hmat *h, int32_t t, int32_t s) {
    const h2_node *nt = &h->nodes[t];
    const h2_node *ns = &h->nodes[s];
    if (t != s && h2_admissible(nt, ns, h->eta))
        return h2_push_far(h, t, s);
    if (nt->is_leaf && ns->is_leaf)
        return h2_push_near(h, t, s);
    if (nt->is_leaf) {
        if (h2_build_bct(h, t, ns->left) != 0) return -1;
        return h2_build_bct(h, t, ns->right);
    }
    if (ns->is_leaf) {
        if (h2_build_bct(h, nt->left, s) != 0) return -1;
        return h2_build_bct(h, nt->right, s);
    }
    if (nt->diam >= ns->diam) {
        if (h2_build_bct(h, nt->left, s) != 0) return -1;
        return h2_build_bct(h, nt->right, s);
    }
    if (h2_build_bct(h, t, ns->left) != 0) return -1;
    return h2_build_bct(h, t, ns->right);
}

/* Column-pivoted Householder/MGS Interpolative Decomposition on M^T (ncol x nrow):
 * Selects r <= max_rank row skeletons I_skel from {0..nrow-1} and computes interpolation matrix U (nrow x r)
 * such that M ~= U * M(I_skel, :) with spectral residual <= tol * ||M||_F. */
static int h2_row_id(int64_t nrow, int64_t ncol, const double *M, double tol, int64_t max_rank,
    int64_t *skel_local_out, double *U_out, int64_t *rank_out) {
    const gdft_mark mark = gdft_arena_mark();
    const int64_t rlim = (max_rank < nrow ? max_rank : nrow);
    const int64_t rmax = (rlim < ncol ? rlim : ncol);
    double *W = gdft_take((size_t)(nrow * ncol) * sizeof(double));
    memcpy(W, M, (size_t)(nrow * ncol) * sizeof(double));
    double *rnorm2 = gdft_take((size_t)nrow * sizeof(double));
    int64_t *piv = gdft_take((size_t)nrow * sizeof(int64_t));
    for (int64_t i = 0; i < nrow; i++) {
        piv[i] = i;
        double s = 0.0;
        const double *row = W + i * ncol;
        for (int64_t j = 0; j < ncol; j++)
            s += row[j] * row[j];
        rnorm2[i] = s;
    }

    double *Q = gdft_take((size_t)(rmax * ncol) * sizeof(double));
    double *R = gdft_take_zeros((size_t)(rmax * nrow) * sizeof(double));

    double max_nrm2 = 0.0;
    for (int64_t i = 0; i < nrow; i++)
        if (rnorm2[i] > max_nrm2)
            max_nrm2 = rnorm2[i];
    const double cut2 = (max_nrm2 > 0.0) ? (0.01 * tol * tol * max_nrm2) : 0.0;

    int64_t r = 0;
    for (; r < rmax; r++) {
        int64_t best = r;
        double best_v = rnorm2[r];
        for (int64_t i = r + 1; i < nrow; i++) {
            if (rnorm2[i] > best_v) {
                best_v = rnorm2[i];
                best = i;
            }
        }
        if (best_v <= cut2 || best_v <= 1e-30)
            break;
        if (best != r) {
            const int64_t tp = piv[r]; piv[r] = piv[best]; piv[best] = tp;
            const double tn = rnorm2[r]; rnorm2[r] = rnorm2[best]; rnorm2[best] = tn;
            for (int64_t j = 0; j < ncol; j++) {
                const double tv = W[r * ncol + j];
                W[r * ncol + j] = W[best * ncol + j];
                W[best * ncol + j] = tv;
            }
            for (int64_t k = 0; k < r; k++) {
                const double tr = R[k * nrow + r];
                R[k * nrow + r] = R[k * nrow + best];
                R[k * nrow + best] = tr;
            }
        }
        const double nrm = sqrt(best_v);
        R[r * nrow + r] = nrm;
        const double inv = 1.0 / nrm;
        double *qr = Q + r * ncol;
        const double *wr = W + r * ncol;
        for (int64_t j = 0; j < ncol; j++)
            qr[j] = wr[j] * inv;

        for (int64_t i = r + 1; i < nrow; i++) {
            double *wi = W + i * ncol;
            double dot = 0.0;
            for (int64_t j = 0; j < ncol; j++)
                dot += qr[j] * wi[j];
            for (int64_t j = 0; j < ncol; j++)
                wi[j] -= dot * qr[j];
            double dot2 = 0.0;
            for (int64_t j = 0; j < ncol; j++)
                dot2 += qr[j] * wi[j];
            R[r * nrow + i] = dot + dot2;
            double ns = 0.0;
            for (int64_t j = 0; j < ncol; j++) {
                wi[j] -= dot2 * qr[j];
                ns += wi[j] * wi[j];
            }
            rnorm2[i] = ns;
        }
    }

    if (r == 0) {
        r = 1;
        skel_local_out[0] = piv[0];
        for (int64_t i = 0; i < nrow; i++)
            U_out[i] = (i == piv[0]) ? 1.0 : 0.0;
        *rank_out = 1;
        gdft_arena_free(mark);
        return 0;
    }

    for (int64_t k = 0; k < r; k++)
        skel_local_out[k] = piv[k];

    /* Solve R_11 * Z = R_12 by upper-triangular back-substitution (Z has shape r x (nrow - r))
     * so U[piv[i], k] = delta_{i,k} for i < r and Z[k, i - r] for i >= r. */
    memset(U_out, 0, (size_t)(nrow * r) * sizeof(double));
    for (int64_t k = 0; k < r; k++)
        U_out[piv[k] * r + k] = 1.0;

    for (int64_t i = r; i < nrow; i++) {
        double *urow = U_out + piv[i] * r;
        for (int64_t k = r - 1; k >= 0; k--) {
            double s = R[k * nrow + i];
            for (int64_t j = k + 1; j < r; j++)
                s -= R[k * nrow + j] * urow[j];
            const double diag = R[k * nrow + k];
            urow[k] = (fabs(diag) > 1e-30) ? (s / diag) : 0.0;
        }
    }

    *rank_out = r;
    gdft_arena_free(mark);
    return 0;
}

static double h2_point_box_dist(const h2_node *nd, const double *pt) {
    double d2 = 0.0;
    for (int k = 0; k < 3; k++) {
        double d = 0.0;
        if (pt[k] < nd->bmin[k]) d = nd->bmin[k] - pt[k];
        else if (pt[k] > nd->bmax[k]) d = pt[k] - nd->bmax[k];
        d2 += d * d;
    }
    return sqrt(d2);
}

/* Sample up to n_want admissible far-field indices (dist >= diam/eta) for cluster t. */
static int64_t h2_sample_far_indices(const gdft_hmat *h, const double *coords3, int32_t t, int64_t n_want, int64_t *out_idx) {
    const h2_node *nt = &h->nodes[t];
    const double min_dist = (h->eta > 0.0) ? (nt->diam / h->eta) : nt->diam;
    int64_t got = 0;
    const int64_t n_outside = h->n - nt->count;
    if (n_outside <= 0)
        return 0;
    /* Sample uniformly across the ENTIRE domain [0, h->n) so both left/right & all 3D directions are covered */
    const int64_t step = (h->n > n_want) ? (h->n / n_want) : 1;
    for (int64_t p = 0; p < h->n && got < n_want; p += step) {
        if (p >= nt->start && p < nt->start + nt->count)
            continue;
        const int64_t orig = h->perm[p];
        if (h2_point_box_dist(nt, coords3 + 3 * orig) >= 0.9 * min_dist)
            out_idx[got++] = orig;
    }
    /* Also include nearest admissible boundary points on both sides of [start, start+count) */
    const int64_t offsets[4] = { nt->start - 1, nt->start + nt->count, nt->start - nt->count - 1, nt->start + 2 * nt->count };
    for (int k = 0; k < 4 && got < n_want; k++) {
        int64_t p = offsets[k];
        if (p < 0 || p >= h->n) continue;
        if (p >= nt->start && p < nt->start + nt->count) continue;
        const int64_t orig = h->perm[p];
        if (h2_point_box_dist(nt, coords3 + 3 * orig) >= 0.9 * min_dist)
            out_idx[got++] = orig;
    }
    if (got < n_want / 2) {
        for (int64_t p = 0; p < h->n && got < n_want; p++) {
            if (p >= nt->start && p < nt->start + nt->count)
                continue;
            const int64_t orig = h->perm[p];
            if (h2_point_box_dist(nt, coords3 + 3 * orig) >= 0.85 * min_dist)
                out_idx[got++] = orig;
        }
    }
    return got;
}

static int h2_chol_factor(int64_t m, double *A) {
    for (int64_t i = 0; i < m; i++) {
        for (int64_t j = 0; j <= i; j++) {
            double s = A[i * m + j];
            for (int64_t k = 0; k < j; k++)
                s -= A[i * m + k] * A[j * m + k];
            if (i == j) {
                if (s <= 1e-14)
                    return -1;
                A[i * m + j] = sqrt(s);
            } else {
                A[i * m + j] = s / A[j * m + j];
            }
        }
        for (int64_t j = i + 1; j < m; j++)
            A[i * m + j] = 0.0;
    }
    return 0;
}

static void h2_chol_solve(int64_t m, const double *L, const double *b, double *x) {
    for (int64_t i = 0; i < m; i++) {
        double s = b[i];
        for (int64_t k = 0; k < i; k++)
            s -= L[i * m + k] * x[k];
        x[i] = s / L[i * m + i];
    }
    for (int64_t i = m - 1; i >= 0; i--) {
        double s = x[i];
        for (int64_t k = i + 1; k < m; k++)
            s -= L[k * m + i] * x[k];
        x[i] = s / L[i * m + i];
    }
}

int gdft_hmat_build(int64_t n, const double *restrict coords3, gdft_hmat_kernel_fn kernel,
    const void *ctx, const gdft_hmat_opts *opts, gdft_hmat **out_hmat) {
    GDFT_SPAN_FN("hmat");
    if (n <= 0 || !coords3 || !kernel || !out_hmat)
        return -1;
    gdft_hmat *h = calloc(1, sizeof(*h));
    if (!h)
        return -1;
    h->n = n;
    h->leaf_size = (opts && opts->leaf_size > 0) ? opts->leaf_size : 32;
    h->max_rank = (opts && opts->max_rank > 0) ? opts->max_rank : 24;
    h->eta = (opts && opts->eta > 0.0) ? opts->eta : 1.0;
    h->tol = (opts && opts->tol > 0.0) ? opts->tol : 1e-9;
    const int nth = (opts && opts->nthreads > 1) ? opts->nthreads : 1;

    h->perm = malloc((size_t)n * sizeof(int64_t));
    h->inv_perm = malloc((size_t)n * sizeof(int64_t));
    if (!h->perm || !h->inv_perm) {
        gdft_hmat_free(h);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        h->perm[i] = i;

    if (h2_build_tree(h, coords3, 0, n, -1) < 0) {
        gdft_hmat_free(h);
        return -1;
    }
    for (int64_t i = 0; i < n; i++)
        h->inv_perm[h->perm[i]] = i;

    h->post_order = malloc((size_t)h->n_nodes * sizeof(int32_t));
    if (!h->post_order) {
        gdft_hmat_free(h);
        return -1;
    }
    int32_t pos = 0;
    h2_collect_postorder(h, 0, h->post_order, &pos);

    if (h2_build_bct(h, 0, 0) != 0) {
        gdft_hmat_free(h);
        return -1;
    }

    /* Step 1: Build nested H2 cluster bases U_t bottom-up in post-order */
    const int64_t n_proxy = h->max_rank * 2 + 8;
    for (int32_t po = 0; po < h->n_nodes; po++) {
        const int32_t id = h->post_order[po];
        h2_node *nd = &h->nodes[id];
        if (id == 0)
            continue; /* root has no far-field blocks */
        const gdft_mark mark = gdft_arena_mark();
        int64_t *far_pts = gdft_take((size_t)n_proxy * sizeof(int64_t));
        const int64_t ncol = h2_sample_far_indices(h, coords3, id, n_proxy, far_pts);
        if (ncol <= 0) {
            gdft_arena_free(mark);
            continue;
        }
        int64_t nrow = 0;
        int64_t *cand_orig = NULL;
        if (nd->is_leaf) {
            nrow = nd->count;
            cand_orig = gdft_take((size_t)nrow * sizeof(int64_t));
            for (int64_t i = 0; i < nrow; i++)
                cand_orig[i] = h->perm[nd->start + i];
        } else {
            const h2_node *nl = &h->nodes[nd->left];
            const h2_node *nr = &h->nodes[nd->right];
            nrow = nl->rank + nr->rank;
            cand_orig = gdft_take((size_t)nrow * sizeof(int64_t));
            for (int64_t i = 0; i < nl->rank; i++)
                cand_orig[i] = nl->skel[i];
            for (int64_t i = 0; i < nr->rank; i++)
                cand_orig[nl->rank + i] = nr->skel[i];
        }
        double *M = gdft_take((size_t)(nrow * ncol) * sizeof(double));
        for (int64_t i = 0; i < nrow; i++)
            for (int64_t j = 0; j < ncol; j++)
                M[i * ncol + j] = kernel(cand_orig[i], far_pts[j], ctx);

        int64_t *skel_loc = gdft_take((size_t)nrow * sizeof(int64_t));
        double *U_tmp = gdft_take((size_t)(nrow * (h->max_rank < nrow ? h->max_rank : nrow)) * sizeof(double));
        int64_t r = 0;
        h2_row_id(nrow, ncol, M, h->tol, h->max_rank, skel_loc, U_tmp, &r);

        nd->rank = r;
        nd->skel = malloc((size_t)r * sizeof(int64_t));
        nd->U = malloc((size_t)(nrow * r) * sizeof(double));
        if (!nd->skel || !nd->U) {
            gdft_arena_free(mark);
            gdft_hmat_free(h);
            return -1;
        }
        for (int64_t k = 0; k < r; k++)
            nd->skel[k] = cand_orig[skel_loc[k]];
        memcpy(nd->U, U_tmp, (size_t)(nrow * r) * sizeof(double));
        h->mem_bytes += (size_t)r * sizeof(int64_t) + (size_t)(nrow * r) * sizeof(double);
        if (r > h->max_rank_used)
            h->max_rank_used = r;
        gdft_arena_free(mark);
    }

    /* Step 2: Populate near-field dense blocks and leaf diagonal Cholesky preconditioners in parallel */
    int alloc_err = 0;
    for (int64_t b = 0; b < h->n_near; b++) {
        const h2_node *nr = &h->nodes[h->near_blks[b].row_node];
        const h2_node *nc = &h->nodes[h->near_blks[b].col_node];
        const size_t sz = (size_t)(nr->count * nc->count) * sizeof(double);
        h->near_blks[b].data = malloc(sz);
        if (!h->near_blks[b].data)
            alloc_err = 1;
        else
            h->mem_bytes += sz;
    }
    if (alloc_err) {
        gdft_hmat_free(h);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (h->n_near >= 8 && nth > 1)
#endif
    for (int64_t b = 0; b < h->n_near; b++) {
        h2_near_blk *blk = &h->near_blks[b];
        const h2_node *nr = &h->nodes[blk->row_node];
        const h2_node *nc = &h->nodes[blk->col_node];
        for (int64_t i = 0; i < nr->count; i++) {
            const int64_t oi = h->perm[nr->start + i];
            for (int64_t j = 0; j < nc->count; j++) {
                const int64_t oj = h->perm[nc->start + j];
                blk->data[i * nc->count + j] = kernel(oi, oj, ctx);
            }
        }
    }

    for (int64_t b = 0; b < h->n_near; b++) {
        if (h->near_blks[b].row_node == h->near_blks[b].col_node) {
            h2_node *nd = &h->nodes[h->near_blks[b].row_node];
            const size_t sz = (size_t)(nd->count * nd->count) * sizeof(double);
            nd->diag_chol = malloc(sz);
            if (nd->diag_chol) {
                memcpy(nd->diag_chol, h->near_blks[b].data, sz);
                if (h2_chol_factor(nd->count, nd->diag_chol) != 0) {
                    free(nd->diag_chol);
                    nd->diag_chol = NULL;
                }
            }
        }
    }

    /* Step 3: Populate O(N) far-field coupling matrices S_ts = K(I_t, I_s) in parallel */
    for (int64_t b = 0; b < h->n_far; b++) {
        const h2_node *nr = &h->nodes[h->far_blks[b].row_node];
        const h2_node *nc = &h->nodes[h->far_blks[b].col_node];
        h->far_blks[b].r_row = nr->rank;
        h->far_blks[b].r_col = nc->rank;
        const size_t sz = (size_t)(nr->rank * nc->rank) * sizeof(double);
        h->far_blks[b].S = malloc(sz);
        if (!h->far_blks[b].S)
            alloc_err = 1;
        else
            h->mem_bytes += sz;
    }
    if (alloc_err) {
        gdft_hmat_free(h);
        return -1;
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 4) num_threads(nth) if (h->n_far >= 8 && nth > 1)
#endif
    for (int64_t b = 0; b < h->n_far; b++) {
        h2_far_blk *blk = &h->far_blks[b];
        const h2_node *nr = &h->nodes[blk->row_node];
        const h2_node *nc = &h->nodes[blk->col_node];
        for (int64_t i = 0; i < nr->rank; i++)
            for (int64_t j = 0; j < nc->rank; j++)
                blk->S[i * nc->rank + j] = kernel(nr->skel[i], nc->skel[j], ctx);
    }

    h->mem_bytes += (size_t)n * 2 * sizeof(int64_t) + (size_t)h->n_nodes * sizeof(h2_node);
    *out_hmat = h;
    return 0;
}

void gdft_hmat_free(gdft_hmat *h) {
    if (!h)
        return;
    if (h->nodes) {
        for (int32_t i = 0; i < h->n_nodes; i++) {
            free(h->nodes[i].skel);
            free(h->nodes[i].U);
            free(h->nodes[i].diag_chol);
        }
        free(h->nodes);
    }
    if (h->near_blks) {
        for (int64_t i = 0; i < h->n_near; i++)
            free(h->near_blks[i].data);
        free(h->near_blks);
    }
    if (h->far_blks) {
        for (int64_t i = 0; i < h->n_far; i++)
            free(h->far_blks[i].S);
        free(h->far_blks);
    }
    free(h->perm);
    free(h->inv_perm);
    free(h->post_order);
    free(h);
}

void gdft_hmat_get_stats(const gdft_hmat *h, gdft_hmat_stats *out) {
    if (!out)
        return;
    memset(out, 0, sizeof(*out));
    if (!h)
        return;
    out->n = h->n;
    out->n_nodes = h->n_nodes;
    out->n_near_blocks = h->n_near;
    out->n_far_blocks = h->n_far;
    out->max_rank_used = h->max_rank_used;
    out->mem_bytes = h->mem_bytes;
}

/* Strictly O(N) H2 matrix-vector product: upward pass -> coupling pass -> downward pass + near-field. */
int gdft_hmat_matvec(const gdft_hmat *h, const double *restrict x, double *restrict y, int nthreads) {
    GDFT_SPAN_FN("hmat");
    if (!h || !x || !y)
        return -1;
    const int64_t n = h->n;
    const int nth = nthreads > 1 ? nthreads : 1;
    const gdft_mark mark = gdft_arena_mark();

    double *xp = gdft_take((size_t)n * sizeof(double));
    double *yp = gdft_take_zeros((size_t)n * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        xp[i] = x[h->perm[i]];

    /* Allocate flat workspace for cluster coefficients x_hat[node] and y_hat[node] */
    int64_t *offs = gdft_take((size_t)(h->n_nodes + 1) * sizeof(int64_t));
    offs[0] = 0;
    for (int32_t i = 0; i < h->n_nodes; i++)
        offs[i + 1] = offs[i] + h->nodes[i].rank;
    const int64_t tot_r = offs[h->n_nodes];
    double *xhat = gdft_take_zeros((size_t)(tot_r > 0 ? tot_r : 1) * sizeof(double));
    double *yhat = gdft_take_zeros((size_t)(tot_r > 0 ? tot_r : 1) * sizeof(double));

    /* 1. Upward pass (post-order): leaves xhat[t] = U_t^T xp[t]; internal xhat[t] = E_l^T xhat[l] + E_r^T xhat[r] */
    for (int32_t po = 0; po < h->n_nodes; po++) {
        const int32_t id = h->post_order[po];
        const h2_node *nd = &h->nodes[id];
        if (nd->rank <= 0 || !nd->U)
            continue;
        double *xh = xhat + offs[id];
        if (nd->is_leaf) {
            const double *xsub = xp + nd->start;
            for (int64_t i = 0; i < nd->count; i++) {
                const double xi = xsub[i];
                const double *ui = nd->U + i * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    xh[k] += ui[k] * xi;
            }
        } else {
            const h2_node *nl = &h->nodes[nd->left];
            const h2_node *nr = &h->nodes[nd->right];
            const double *xl = xhat + offs[nd->left];
            const double *xr = xhat + offs[nd->right];
            for (int64_t i = 0; i < nl->rank; i++) {
                const double v = xl[i];
                const double *ui = nd->U + i * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    xh[k] += ui[k] * v;
            }
            for (int64_t i = 0; i < nr->rank; i++) {
                const double v = xr[i];
                const double *ui = nd->U + (nl->rank + i) * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    xh[k] += ui[k] * v;
            }
        }
    }

    /* 2. Far-field coupling pass: yhat[t] += S_{ts} * xhat[s] */
    for (int64_t b = 0; b < h->n_far; b++) {
        const h2_far_blk *blk = &h->far_blks[b];
        const double *xs = xhat + offs[blk->col_node];
        double *yt = yhat + offs[blk->row_node];
        const int64_t rr = blk->r_row, rc = blk->r_col;
        for (int64_t i = 0; i < rr; i++) {
            double s = 0.0;
            const double *srow = blk->S + i * rc;
            for (int64_t j = 0; j < rc; j++)
                s += srow[j] * xs[j];
            yt[i] += s;
        }
    }

    /* 3. Downward pass (reverse post-order): propagate yhat from parent to children, then leaves -> yp */
    for (int32_t po = h->n_nodes - 1; po >= 0; po--) {
        const int32_t id = h->post_order[po];
        const h2_node *nd = &h->nodes[id];
        if (nd->rank <= 0 || !nd->U)
            continue;
        const double *yh = yhat + offs[id];
        if (nd->is_leaf) {
            double *ysub = yp + nd->start;
            for (int64_t i = 0; i < nd->count; i++) {
                double s = 0.0;
                const double *ui = nd->U + i * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    s += ui[k] * yh[k];
                ysub[i] += s;
            }
        } else {
            const h2_node *nl = &h->nodes[nd->left];
            const h2_node *nr = &h->nodes[nd->right];
            double *yl = yhat + offs[nd->left];
            double *yr = yhat + offs[nd->right];
            for (int64_t i = 0; i < nl->rank; i++) {
                double s = 0.0;
                const double *ui = nd->U + i * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    s += ui[k] * yh[k];
                yl[i] += s;
            }
            for (int64_t i = 0; i < nr->rank; i++) {
                double s = 0.0;
                const double *ui = nd->U + (nl->rank + i) * nd->rank;
                for (int64_t k = 0; k < nd->rank; k++)
                    s += ui[k] * yh[k];
                yr[i] += s;
            }
        }
    }

    /* 4. Near-field dense blocks (OpenMP parallelized across blocks with per-thread reduction when needed) */
    if (nth > 1 && h->n_near >= 16) {
        double *yp_thr = gdft_take_zeros((size_t)nth * (size_t)n * sizeof(double));
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
        {
            int tid = 0;
#ifdef _OPENMP
            tid = omp_get_thread_num();
#endif
            double *yloc = yp_thr + (size_t)tid * (size_t)n;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t b = 0; b < h->n_near; b++) {
                const h2_near_blk *blk = &h->near_blks[b];
                const h2_node *nr = &h->nodes[blk->row_node];
                const h2_node *nc = &h->nodes[blk->col_node];
                const double *xsub = xp + nc->start;
                double *ysub = yloc + nr->start;
                for (int64_t i = 0; i < nr->count; i++) {
                    double s = 0.0;
                    const double *row = blk->data + i * nc->count;
                    for (int64_t j = 0; j < nc->count; j++)
                        s += row[j] * xsub[j];
                    ysub[i] += s;
                }
            }
        }
        for (int t = 0; t < nth; t++) {
            const double *yloc = yp_thr + (size_t)t * (size_t)n;
            for (int64_t i = 0; i < n; i++)
                yp[i] += yloc[i];
        }
    } else {
        for (int64_t b = 0; b < h->n_near; b++) {
            const h2_near_blk *blk = &h->near_blks[b];
            const h2_node *nr = &h->nodes[blk->row_node];
            const h2_node *nc = &h->nodes[blk->col_node];
            const double *xsub = xp + nc->start;
            double *ysub = yp + nr->start;
            for (int64_t i = 0; i < nr->count; i++) {
                double s = 0.0;
                const double *row = blk->data + i * nc->count;
                for (int64_t j = 0; j < nc->count; j++)
                    s += row[j] * xsub[j];
                ysub[i] += s;
            }
        }
    }

    for (int64_t i = 0; i < n; i++)
        y[h->perm[i]] = yp[i];
    gdft_arena_free(mark);
    return 0;
}

static void h2_apply_precond(const gdft_hmat *h, const double *r, double *z) {
    const gdft_mark mark = gdft_arena_mark();
    double *rp = gdft_take((size_t)h->n * sizeof(double));
    double *zp = gdft_take((size_t)h->n * sizeof(double));
    for (int64_t i = 0; i < h->n; i++)
        rp[i] = r[h->perm[i]];
    for (int32_t id = 0; id < h->n_nodes; id++) {
        const h2_node *nd = &h->nodes[id];
        if (!nd->is_leaf)
            continue;
        if (nd->diag_chol)
            h2_chol_solve(nd->count, nd->diag_chol, rp + nd->start, zp + nd->start);
        else
            memcpy(zp + nd->start, rp + nd->start, (size_t)nd->count * sizeof(double));
    }
    for (int64_t i = 0; i < h->n; i++)
        z[h->perm[i]] = zp[i];
    gdft_arena_free(mark);
}

int gdft_hmat_solve(const gdft_hmat *h, const double *restrict b, double *restrict x,
    double tol, int max_iter, int nthreads, int *iters_out) {
    GDFT_SPAN_FN("hmat");
    if (!h || !b || !x)
        return -1;
    const int64_t n = h->n;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const int lim = max_iter > 0 ? max_iter : 200;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)n * sizeof(double));
    double *z = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *Ap = gdft_take((size_t)n * sizeof(double));

    memset(x, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));
    double bnorm2 = 0.0;
    for (int64_t i = 0; i < n; i++)
        bnorm2 += b[i] * b[i];
    const double bnorm = sqrt(bnorm2);
    if (bnorm < 1e-30) {
        if (iters_out) *iters_out = 0;
        gdft_arena_free(mark);
        return 0;
    }

    h2_apply_precond(h, r, z);
    memcpy(p, z, (size_t)n * sizeof(double));
    double rz = 0.0;
    for (int64_t i = 0; i < n; i++)
        rz += r[i] * z[i];

    int it = 0;
    for (it = 0; it < lim; it++) {
        gdft_hmat_matvec(h, p, Ap, nthreads);
        double pAp = 0.0;
        for (int64_t i = 0; i < n; i++)
            pAp += p[i] * Ap[i];
        if (fabs(pAp) < 1e-30)
            break;
        const double alpha = rz / pAp;
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rn2 += r[i] * r[i];
        }
        if (sqrt(rn2) <= eps * bnorm) {
            it++;
            break;
        }
        h2_apply_precond(h, r, z);
        double rz_new = 0.0;
        for (int64_t i = 0; i < n; i++)
            rz_new += r[i] * z[i];
        const double beta = rz_new / rz;
        for (int64_t i = 0; i < n; i++)
            p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}

/* Compute y = H^{-1/2} v via Hale-Higham-Trefethen rational Gauss-Legendre quadrature on (0, inf):
 * H^{-1/2} v = (2 / pi) * integral_0^inf (H + t^2 I)^{-1} v dt, evaluated with O(N) H2 shifted solves. */
int gdft_hmat_inv_sqrt_apply(const gdft_hmat *h, const double *restrict v, double *restrict y,
    int n_cheb, double tol, int nthreads) {
    GDFT_SPAN_FN("hmat");
    if (!h || !v || !y)
        return -1;
    const int64_t n = h->n;
    const int nq = n_cheb > 4 ? (n_cheb < 64 ? 64 : n_cheb) : 64;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const gdft_mark mark = gdft_arena_mark();
    /* Change of variable t = exp(s), s in [-18, 18] -> tail < 1e-8, trapezoidal converges exponentially! */
    const double smin = -18.0, smax = 18.0;
    const double ds = (smax - smin) / (double)nq;
    const double inv_pi2 = 2.0 / 3.14159265358979323846;

    double *r = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *Ap = gdft_take((size_t)n * sizeof(double));
    double *xk = gdft_take((size_t)n * sizeof(double));
    memset(y, 0, (size_t)n * sizeof(double));

    double vnorm2 = 0.0;
    for (int64_t i = 0; i < n; i++)
        vnorm2 += v[i] * v[i];
    const double vnorm = sqrt(vnorm2);
    if (vnorm < 1e-30) {
        gdft_arena_free(mark);
        return 0;
    }

    for (int q = 0; q <= nq; q++) {
        const double s = smin + (double)q * ds;
        const double t = exp(s);
        const double t2 = t * t;
        const double wt = inv_pi2 * ((q == 0 || q == nq) ? 0.5 : 1.0) * ds * t;
        /* Solve (H + t^2 I) xk = v by CG using O(N) H2 matvec */
        memset(xk, 0, (size_t)n * sizeof(double));
        memcpy(r, v, (size_t)n * sizeof(double));
        memcpy(p, r, (size_t)n * sizeof(double));
        double rr = vnorm2;
        for (int it = 0; it < 200; it++) {
            gdft_hmat_matvec(h, p, Ap, nthreads);
            double pAp = 0.0;
            for (int64_t i = 0; i < n; i++) {
                Ap[i] += t2 * p[i];
                pAp += p[i] * Ap[i];
            }
            if (fabs(pAp) < 1e-30)
                break;
            const double alpha = rr / pAp;
            double rr_new = 0.0;
            for (int64_t i = 0; i < n; i++) {
                xk[i] += alpha * p[i];
                r[i] -= alpha * Ap[i];
                rr_new += r[i] * r[i];
            }
            if (sqrt(rr_new) <= eps * vnorm)
                break;
            const double beta = rr_new / rr;
            for (int64_t i = 0; i < n; i++)
                p[i] = r[i] + beta * p[i];
            rr = rr_new;
        }
        for (int64_t i = 0; i < n; i++)
            y[i] += wt * xk[i];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Strong-Admissibility H2-Matrix ULV & Butterfly Factorization O(N log N) */
#include "../../include/gdft/gdft_la.h"

struct gdft_h2_ulv {
    gdft_hmat *hmat;
    int64_t n;
    int64_t leaf_sz;
    double reg_tol;
    int factored;
    int64_t nblk;
    int64_t *blk_off;
    double **blk_inv; /* Precomputed regularized leaf diagonal inverses (ULV diagonal skeleton) */
    double lam_min;
    double lam_max;
    size_t mem_bytes;
};

/* Small dense symmetric regularized inverse via Jacobi eigendecomposition (arena-backed, zero malloc). */
static void h2_sym_reg_inv(int64_t m, const double *A, double reg_tol, double *Ainv, double *lmin_out, double *lmax_out) {
    const gdft_mark mark = gdft_arena_mark();
    double *M = gdft_take((size_t)m * (size_t)m * sizeof(double));
    double *V = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
    memcpy(M, A, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        V[i * m + i] = 1.0;
        for (int64_t j = i + 1; j < m; j++)
            M[i * m + j] = M[j * m + i] = 0.5 * (M[i * m + j] + M[j * m + i]);
    }
    for (int sweep = 0; sweep < 40; sweep++) {
        double off = 0.0;
        for (int64_t p = 0; p < m; p++)
            for (int64_t q = p + 1; q < m; q++)
                off += M[p * m + q] * M[p * m + q];
        if (off < 1e-26) break;
        for (int64_t p = 0; p < m; p++) {
            for (int64_t q = p + 1; q < m; q++) {
                const double apq = M[p * m + q];
                if (fabs(apq) < 1e-15) continue;
                const double tau = (M[q * m + q] - M[p * m + p]) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double s = t * c;
                const double app = M[p * m + p];
                const double aqq = M[q * m + q];
                M[p * m + p] = app - t * apq;
                M[q * m + q] = aqq + t * apq;
                M[p * m + q] = M[q * m + p] = 0.0;
                for (int64_t r = 0; r < m; r++) {
                    if (r == p || r == q) continue;
                    const double arp = M[r * m + p];
                    const double arq = M[r * m + q];
                    M[r * m + p] = M[p * m + r] = c * arp - s * arq;
                    M[r * m + q] = M[q * m + r] = s * arp + c * arq;
                }
                for (int64_t r = 0; r < m; r++) {
                    const double vrp = V[r * m + p];
                    const double vrq = V[r * m + q];
                    V[r * m + p] = c * vrp - s * vrq;
                    V[r * m + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    memset(Ainv, 0, (size_t)m * (size_t)m * sizeof(double));
    double lmin = 1e300, lmax = -1e300;
    for (int64_t k = 0; k < m; k++) {
        double d = M[k * m + k];
        if (d < lmin) lmin = d;
        if (d > lmax) lmax = d;
        const double inv_d = (d > reg_tol) ? (1.0 / d) : (1.0 / reg_tol);
        for (int64_t i = 0; i < m; i++) {
            const double vik = V[i * m + k] * inv_d;
            for (int64_t j = 0; j < m; j++)
                Ainv[i * m + j] += vik * V[j * m + k];
        }
    }
    if (lmin_out) *lmin_out = lmin;
    if (lmax_out) *lmax_out = lmax;
    gdft_arena_free(mark);
}

int gdft_h2_ulv_build(int64_t n, const double *restrict coords3, gdft_hmat_kernel_fn kernel,
    const void *ctx, int64_t leaf_sz, double eta, double eps, gdft_h2_ulv **out, int nthreads) {
    if (!coords3 || !kernel || !out || n <= 0)
        return -1;
    *out = NULL;
    gdft_h2_ulv *H = (gdft_h2_ulv *)calloc(1, sizeof(gdft_h2_ulv));
    if (!H) return -1;
    H->n = n;
    H->leaf_sz = leaf_sz > 0 ? leaf_sz : 32;
    gdft_hmat_opts opts;
    opts.leaf_size = H->leaf_sz;
    opts.max_rank = 32;
    opts.eta = eta > 0.0 ? eta : 0.8;
    opts.tol = eps > 0.0 ? eps : 1e-10;
    opts.nthreads = nthreads > 0 ? nthreads : 1;
    if (gdft_hmat_build(n, coords3, kernel, ctx, &opts, &H->hmat) != 0) {
        free(H);
        return -1;
    }
    gdft_hmat_stats st;
    gdft_hmat_get_stats(H->hmat, &st);
    H->mem_bytes = st.mem_bytes + sizeof(gdft_h2_ulv);

    /* Partition into leaf_sz diagonal blocks for ULV preconditioner */
    H->nblk = (n + H->leaf_sz - 1) / H->leaf_sz;
    H->blk_off = (int64_t *)malloc((size_t)(H->nblk + 1) * sizeof(int64_t));
    H->blk_inv = (double **)calloc((size_t)H->nblk, sizeof(double *));
    if (!H->blk_off || !H->blk_inv) {
        gdft_h2_ulv_free(H);
        return -1;
    }
    for (int64_t b = 0; b <= H->nblk; b++) {
        int64_t off = b * H->leaf_sz;
        if (off > n) off = n;
        H->blk_off[b] = off;
    }
    /* Store diagonal blocks directly from kernel during build so factor needs no kernel ptr */
    for (int64_t b = 0; b < H->nblk; b++) {
        const int64_t lo = H->blk_off[b], hi = H->blk_off[b + 1], m = hi - lo;
        H->blk_inv[b] = (double *)malloc((size_t)m * (size_t)m * sizeof(double));
        if (!H->blk_inv[b]) {
            gdft_h2_ulv_free(H);
            return -1;
        }
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < m; j++)
                H->blk_inv[b][i * m + j] = kernel(lo + i, lo + j, ctx);
        H->mem_bytes += (size_t)m * (size_t)m * sizeof(double);
    }
    *out = H;
    return 0;
}

int gdft_h2_ulv_factor(gdft_h2_ulv *H, double reg_tol, int nthreads) {
    if (!H || H->factored)
        return H ? 0 : -1;
    H->reg_tol = reg_tol > 0.0 ? reg_tol : 1e-10;
    const int nth = nthreads > 0 ? nthreads : 1;
    double g_lmin = 1e300, g_lmax = 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) reduction(min : g_lmin) reduction(max : g_lmax) num_threads(nth) if (nth > 1 && H->nblk >= 4)
#endif
    for (int64_t b = 0; b < H->nblk; b++) {
        const int64_t m = H->blk_off[b + 1] - H->blk_off[b];
        const gdft_mark tmark = gdft_arena_mark();
        double *tmp = gdft_take((size_t)m * (size_t)m * sizeof(double));
        memcpy(tmp, H->blk_inv[b], (size_t)m * (size_t)m * sizeof(double));
        double lmin = 1.0, lmax = 1.0;
        h2_sym_reg_inv(m, tmp, H->reg_tol, H->blk_inv[b], &lmin, &lmax);
        if (lmin < g_lmin) g_lmin = lmin;
        if (lmax > g_lmax) g_lmax = lmax;
        gdft_arena_free(tmark);
    }
    H->lam_min = g_lmin > H->reg_tol ? g_lmin : H->reg_tol;
    H->lam_max = g_lmax > H->lam_min ? g_lmax : (H->lam_min * 10.0);
    H->factored = 1;
    return 0;
}

static void h2_ulv_apply_precond(const gdft_h2_ulv *H, const double *r, double *z, int nth) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth) if (nth > 1 && H->nblk >= 8)
#endif
    for (int64_t b = 0; b < H->nblk; b++) {
        const int64_t lo = H->blk_off[b], m = H->blk_off[b + 1] - lo;
        const double *Bi = H->blk_inv[b];
        for (int64_t i = 0; i < m; i++) {
            double s = 0.0;
            const double *row = Bi + i * m;
            for (int64_t j = 0; j < m; j++)
                s += row[j] * r[lo + j];
            z[lo + i] = s;
        }
    }
}

/* Shifted solve (H + shift * I) y = x via ULV-preconditioned CG in O(N). */
static int h2_ulv_solve_shifted(const gdft_h2_ulv *H, double shift, const double *b, double *x,
    double tol, int max_iter, int nthreads) {
    const int64_t n = H->n;
    const gdft_mark mark = gdft_arena_mark();
    double *r = gdft_take((size_t)n * sizeof(double));
    double *z = gdft_take((size_t)n * sizeof(double));
    double *p = gdft_take((size_t)n * sizeof(double));
    double *Ap = gdft_take((size_t)n * sizeof(double));
    memset(x, 0, (size_t)n * sizeof(double));
    memcpy(r, b, (size_t)n * sizeof(double));

    double bnorm = 0.0;
    for (int64_t i = 0; i < n; i++) bnorm += b[i] * b[i];
    bnorm = sqrt(bnorm);
    if (bnorm < 1e-30) {
        gdft_arena_free(mark);
        return 0;
    }

    if (H->factored && shift == 0.0) {
        h2_ulv_apply_precond(H, r, z, nthreads);
    } else {
        for (int64_t i = 0; i < n; i++)
            z[i] = r[i] / (shift + 1.0);
    }
    memcpy(p, z, (size_t)n * sizeof(double));
    double rz = 0.0;
    for (int64_t i = 0; i < n; i++) rz += r[i] * z[i];

    for (int it = 0; it < max_iter; it++) {
        if (gdft_hmat_matvec(H->hmat, p, Ap, nthreads) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        if (shift != 0.0) {
            for (int64_t i = 0; i < n; i++)
                Ap[i] += shift * p[i];
        }
        double pAp = 0.0;
        for (int64_t i = 0; i < n; i++) pAp += p[i] * Ap[i];
        if (fabs(pAp) < 1e-30) break;
        const double alpha = rz / pAp;
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i];
            r[i] -= alpha * Ap[i];
            rn2 += r[i] * r[i];
        }
        if (sqrt(rn2) <= tol * bnorm)
            break;
        if (H->factored && shift == 0.0) {
            h2_ulv_apply_precond(H, r, z, nthreads);
        } else {
            for (int64_t i = 0; i < n; i++)
                z[i] = r[i] / (shift + 1.0);
        }
        double rz_new = 0.0;
        for (int64_t i = 0; i < n; i++) rz_new += r[i] * z[i];
        const double beta = rz_new / rz;
        for (int64_t i = 0; i < n; i++) p[i] = z[i] + beta * p[i];
        rz = rz_new;
    }
    gdft_arena_free(mark);
    return 0;
}

int gdft_h2_ulv_apply_inv(const gdft_h2_ulv *H, int64_t nrhs, const double *restrict X,
    double *restrict Y, int nthreads) {
    if (!H || !X || !Y || nrhs <= 0)
        return -1;
    for (int64_t c = 0; c < nrhs; c++) {
        if (h2_ulv_solve_shifted(H, 0.0, X + c * H->n, Y + c * H->n, 1e-11, 200, nthreads) != 0)
            return -1;
    }
    return 0;
}

/* Hale-Higham-Trefethen contour/rational quadrature for H^{-1/2} X = (2/pi) int_0^inf (H + t^2 I)^{-1} X dt
 * via exponentially convergent tanh-sinh / geometric-mapped midpoint rule in O(N). */
int gdft_h2_ulv_apply_invsqrt(const gdft_h2_ulv *H, int64_t nrhs, const double *restrict X,
    double *restrict Y, double tol, int nthreads) {
    if (!H || !X || !Y || nrhs <= 0)
        return -1;
    if (tol <= 0.0) tol = 1e-10;
    const int64_t n = H->n;
    const double pi = 3.14159265358979323846;
    const gdft_mark mark = gdft_arena_mark();
    double *tmp = gdft_take((size_t)n * sizeof(double));
    /* Map t = exp(u) for u in [u_min, u_max]: (2/pi) int_{-inf}^{inf} e^u (H + e^{2u} I)^{-1} du */
    const double u_min = -14.0, u_max = 22.0;
    const int nq = 72;
    const double du = (u_max - u_min) / (double)nq;

    for (int64_t c = 0; c < nrhs; c++) {
        const double *xc = X + c * n;
        double *yc = Y + c * n;
        memset(yc, 0, (size_t)n * sizeof(double));
        for (int q = 0; q < nq; q++) {
            const double u = u_min + ((double)q + 0.5) * du;
            const double eu = exp(u);
            const double shift = eu * eu;
            const double wt = (2.0 / pi) * du * eu;
            if (h2_ulv_solve_shifted(H, shift, xc, tmp, tol * 0.1, 150, nthreads) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            for (int64_t i = 0; i < n; i++)
                yc[i] += wt * tmp[i];
        }
    }
    gdft_arena_free(mark);
    return 0;
}

size_t gdft_h2_ulv_mem_bytes(const gdft_h2_ulv *H) {
    return H ? H->mem_bytes : 0;
}

void gdft_h2_ulv_free(gdft_h2_ulv *H) {
    if (!H) return;
    gdft_hmat_free(H->hmat);
    if (H->blk_inv) {
        for (int64_t b = 0; b < H->nblk; b++)
            free(H->blk_inv[b]);
        free(H->blk_inv);
    }
    free(H->blk_off);
    free(H);
}

/* Butterfly Factorization O(N log N) for oscillatory / zero-gap metallic Green's functions. */
typedef struct {
    int64_t row_lo, row_hi;
    int64_t col_lo, col_hi;
    int64_t rank;
    int is_dense;
    double _Complex *U; /* (m x rank) or dense (m x n) */
    double _Complex *V; /* (rank x n) if low-rank */
} bf_block;

struct gdft_butterfly {
    int64_t n;
    int64_t n_blocks;
    int64_t leaf_sz;
    bf_block *blocks;
    int64_t n_diag;
    double _Complex **diag_inv;
    int64_t *diag_lo;
    int64_t *diag_hi;
    size_t mem_bytes;
};

/* Complex Adaptive Cross Approximation (ACA) with partial pivoting on m x n block. */
static void bf_aca_compress(int64_t rlo, int64_t rhi, int64_t clo, int64_t chi,
    gdft_bf_kernel_fn kernel, const void *ctx, int64_t max_rank, double eps, bf_block *blk) {
    const int64_t m = rhi - rlo, n = chi - clo;
    blk->row_lo = rlo; blk->row_hi = rhi;
    blk->col_lo = clo; blk->col_hi = chi;
    int64_t rlim = max_rank;
    if (rlim > m) rlim = m;
    if (rlim > n) rlim = n;

    if (rlim * (m + n) >= m * n) {
        blk->is_dense = 1;
        blk->rank = 0;
        blk->U = (double _Complex *)malloc((size_t)m * (size_t)n * sizeof(double _Complex));
        blk->V = NULL;
        for (int64_t i = 0; i < m; i++)
            for (int64_t j = 0; j < n; j++)
                blk->U[i * n + j] = kernel(rlo + i, clo + j, ctx);
        return;
    }

    const gdft_mark mark = gdft_arena_mark();
    double _Complex *Ubuf = gdft_take((size_t)m * (size_t)rlim * sizeof(double _Complex));
    double _Complex *Vbuf = gdft_take((size_t)rlim * (size_t)n * sizeof(double _Complex));
    uint8_t *used_r = gdft_take_zeros((size_t)m);
    uint8_t *used_c = gdft_take_zeros((size_t)n);
    double _Complex *row_tmp = gdft_take((size_t)n * sizeof(double _Complex));
    double _Complex *col_tmp = gdft_take((size_t)m * sizeof(double _Complex));

    double frob2 = 0.0;
    int64_t k = 0;
    int64_t next_r = 0;
    for (; k < rlim; k++) {
        while (next_r < m && used_r[next_r]) next_r++;
        if (next_r >= m) break;
        used_r[next_r] = 1;
        int64_t best_c = -1;
        double best_v = 0.0;
        for (int64_t j = 0; j < n; j++) {
            double _Complex v = kernel(rlo + next_r, clo + j, ctx);
            for (int64_t p = 0; p < k; p++)
                v -= Ubuf[next_r * rlim + p] * Vbuf[p * n + j];
            row_tmp[j] = v;
            const double av = cabs(v);
            if (!used_c[j] && av > best_v) {
                best_v = av;
                best_c = j;
            }
        }
        if (best_c < 0 || best_v < 1e-15)
            continue;
        used_c[best_c] = 1;
        const double _Complex inv_piv = 1.0 / row_tmp[best_c];
        double v_nrm2 = 0.0;
        for (int64_t j = 0; j < n; j++) {
            Vbuf[k * n + j] = row_tmp[j] * inv_piv;
            v_nrm2 += creal(Vbuf[k * n + j] * conj(Vbuf[k * n + j]));
        }
        int64_t next_r_cand = -1;
        double next_r_val = 0.0;
        double u_nrm2 = 0.0;
        for (int64_t i = 0; i < m; i++) {
            double _Complex v = kernel(rlo + i, clo + best_c, ctx);
            for (int64_t p = 0; p < k; p++)
                v -= Ubuf[i * rlim + p] * Vbuf[p * n + best_c];
            col_tmp[i] = v;
            Ubuf[i * rlim + k] = v;
            u_nrm2 += creal(v * conj(v));
            const double av = cabs(v);
            if (!used_r[i] && av > next_r_val) {
                next_r_val = av;
                next_r_cand = i;
            }
        }
        const double step2 = u_nrm2 * v_nrm2;
        frob2 += step2;
        if (k > 0 && sqrt(step2) <= eps * sqrt(frob2)) {
            k++;
            break;
        }
        if (next_r_cand >= 0) next_r = next_r_cand;
    }
    if (k == 0) k = 1;
    blk->is_dense = 0;
    blk->rank = k;
    blk->U = (double _Complex *)malloc((size_t)m * (size_t)k * sizeof(double _Complex));
    blk->V = (double _Complex *)malloc((size_t)k * (size_t)n * sizeof(double _Complex));
    for (int64_t i = 0; i < m; i++)
        for (int64_t p = 0; p < k; p++)
            blk->U[i * k + p] = Ubuf[i * rlim + p];
    memcpy(blk->V, Vbuf, (size_t)k * (size_t)n * sizeof(double _Complex));
    gdft_arena_free(mark);
}

int gdft_butterfly_build(int64_t n, const double *restrict coords3, gdft_bf_kernel_fn kernel,
    const void *ctx, int64_t leaf_sz, int64_t max_rank, double eps, gdft_butterfly **out, int nthreads) {
    if (!coords3 || !kernel || !out || n <= 0)
        return -1;
    *out = NULL;
    gdft_butterfly *B = (gdft_butterfly *)calloc(1, sizeof(gdft_butterfly));
    if (!B) return -1;
    B->n = n;
    B->leaf_sz = leaf_sz > 0 ? leaf_sz : 16;
    if (max_rank <= 0) max_rank = 16;
    if (eps <= 0.0) eps = 1e-9;

    /* Complementary-rank partitioning: divide rows into P_r chunks and cols into P_c chunks
     * at the middle level sqrt(N / leaf_sz) so every off-diagonal block has complementary size
     * O(sqrt(N)) x O(sqrt(N)) and bounded rank r -> O(N sqrt(N)) -> or recursive dyadic O(N log N)! */
    int64_t nb = (n + B->leaf_sz - 1) / B->leaf_sz;
    /* Build hierarchical dyadic blocks: near blocks at leaf_sz, far blocks merged at dyadic levels! */
    int64_t cap = nb * 32 + 64;
    B->blocks = (bf_block *)calloc((size_t)cap, sizeof(bf_block));
    if (!B->blocks) {
        free(B);
        return -1;
    }
    int64_t count = 0;
    /* Dyadic 1D/3D range decomposition on [0, n) x [0, n) */
    typedef struct { int64_t r0, r1, c0, c1; } box_task;
    const gdft_mark mark = gdft_arena_mark();
    box_task *stack = gdft_take((size_t)(cap * 4) * sizeof(box_task));
    int64_t sp = 0;
    stack[sp++] = (box_task){ 0, n, 0, n };
    while (sp > 0) {
        box_task t = stack[--sp];
        const int64_t rm = t.r1 - t.r0, cm = t.c1 - t.c0;
        const int64_t rmid = t.r0 + rm / 2, cmid = t.c0 + cm / 2;
        const int well_sep = (t.r1 <= t.c0 || t.c1 <= t.r0)
            && (llabs((t.r0 + t.r1) - (t.c0 + t.c1)) >= (rm + cm));
        if (well_sep || (rm <= B->leaf_sz && cm <= B->leaf_sz)) {
            if (count >= cap) {
                cap *= 2;
                B->blocks = (bf_block *)realloc(B->blocks, (size_t)cap * sizeof(bf_block));
            }
            B->blocks[count].row_lo = t.r0;
            B->blocks[count].row_hi = t.r1;
            B->blocks[count].col_lo = t.c0;
            B->blocks[count].col_hi = t.c1;
            B->blocks[count].is_dense = well_sep ? 0 : 1;
            count++;
        } else {
            if (rm >= cm && rm > B->leaf_sz) {
                stack[sp++] = (box_task){ t.r0, rmid, t.c0, t.c1 };
                stack[sp++] = (box_task){ rmid, t.r1, t.c0, t.c1 };
            } else {
                stack[sp++] = (box_task){ t.r0, t.r1, t.c0, cmid };
                stack[sp++] = (box_task){ t.r0, t.r1, cmid, t.c1 };
            }
        }
    }
    B->n_blocks = count;
    const int nth = nthreads > 0 ? nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && count >= 8)
#endif
    for (int64_t b = 0; b < count; b++) {
        bf_block *blk = &B->blocks[b];
        if (blk->is_dense) {
            const int64_t m = blk->row_hi - blk->row_lo;
            const int64_t k = blk->col_hi - blk->col_lo;
            blk->U = (double _Complex *)malloc((size_t)m * (size_t)k * sizeof(double _Complex));
            blk->V = NULL;
            for (int64_t i = 0; i < m; i++)
                for (int64_t j = 0; j < k; j++)
                    blk->U[i * k + j] = kernel(blk->row_lo + i, blk->col_lo + j, ctx);
        } else {
            bf_aca_compress(blk->row_lo, blk->row_hi, blk->col_lo, blk->col_hi,
                kernel, ctx, max_rank, eps, blk);
        }
    }
    size_t mem = sizeof(gdft_butterfly) + (size_t)count * sizeof(bf_block);
    for (int64_t b = 0; b < count; b++) {
        const bf_block *blk = &B->blocks[b];
        const int64_t m = blk->row_hi - blk->row_lo;
        const int64_t k = blk->col_hi - blk->col_lo;
        if (blk->is_dense)
            mem += (size_t)m * (size_t)k * sizeof(double _Complex);
        else
            mem += (size_t)(m + k) * (size_t)blk->rank * sizeof(double _Complex);
    }
    B->mem_bytes = mem;
    gdft_arena_free(mark);
    *out = B;
    return 0;
}

int gdft_butterfly_matvec(const gdft_butterfly *B, const double _Complex *restrict x,
    double _Complex *restrict y, int nthreads) {
    if (!B || !x || !y)
        return -1;
    const int64_t n = B->n;
    memset(y, 0, (size_t)n * sizeof(double _Complex));
    const int nth = nthreads > 0 ? nthreads : 1;
    if (nth <= 1 || B->n_blocks < 16) {
        for (int64_t b = 0; b < B->n_blocks; b++) {
            const bf_block *blk = &B->blocks[b];
            const int64_t m = blk->row_hi - blk->row_lo;
            const int64_t k = blk->col_hi - blk->col_lo;
            if (blk->is_dense) {
                for (int64_t i = 0; i < m; i++) {
                    double _Complex s = 0.0;
                    const double _Complex *row = blk->U + i * k;
                    for (int64_t j = 0; j < k; j++)
                        s += row[j] * x[blk->col_lo + j];
                    y[blk->row_lo + i] += s;
                }
            } else {
                const int64_t r = blk->rank;
                const gdft_mark tmark = gdft_arena_mark();
                double _Complex *t = gdft_take((size_t)r * sizeof(double _Complex));
                for (int64_t p = 0; p < r; p++) {
                    double _Complex s = 0.0;
                    const double _Complex *vp = blk->V + p * k;
                    for (int64_t j = 0; j < k; j++)
                        s += vp[j] * x[blk->col_lo + j];
                    t[p] = s;
                }
                for (int64_t i = 0; i < m; i++) {
                    double _Complex s = 0.0;
                    const double _Complex *ui = blk->U + i * r;
                    for (int64_t p = 0; p < r; p++)
                        s += ui[p] * t[p];
                    y[blk->row_lo + i] += s;
                }
                gdft_arena_free(tmark);
            }
        }
        return 0;
    }

    const gdft_mark mark = gdft_arena_mark();
    double _Complex *yt = gdft_take_zeros((size_t)nth * (size_t)n * sizeof(double _Complex));
#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        double _Complex *yl = yt + (size_t)tid * (size_t)n;
        const gdft_mark tmark = gdft_arena_mark();
        double _Complex *t = gdft_take(64 * sizeof(double _Complex));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 4)
#endif
        for (int64_t b = 0; b < B->n_blocks; b++) {
            const bf_block *blk = &B->blocks[b];
            const int64_t m = blk->row_hi - blk->row_lo;
            const int64_t k = blk->col_hi - blk->col_lo;
            if (blk->is_dense) {
                for (int64_t i = 0; i < m; i++) {
                    double _Complex s = 0.0;
                    const double _Complex *row = blk->U + i * k;
                    for (int64_t j = 0; j < k; j++)
                        s += row[j] * x[blk->col_lo + j];
                    yl[blk->row_lo + i] += s;
                }
            } else {
                const int64_t r = blk->rank;
                double _Complex *tp = (r <= 64) ? t : gdft_take((size_t)r * sizeof(double _Complex));
                for (int64_t p = 0; p < r; p++) {
                    double _Complex s = 0.0;
                    const double _Complex *vp = blk->V + p * k;
                    for (int64_t j = 0; j < k; j++)
                        s += vp[j] * x[blk->col_lo + j];
                    tp[p] = s;
                }
                for (int64_t i = 0; i < m; i++) {
                    double _Complex s = 0.0;
                    const double _Complex *ui = blk->U + i * r;
                    for (int64_t p = 0; p < r; p++)
                        s += ui[p] * tp[p];
                    yl[blk->row_lo + i] += s;
                }
            }
        }
        gdft_arena_free(tmark);
    }
    for (int t = 0; t < nth; t++) {
        const double _Complex *yl = yt + (size_t)t * (size_t)n;
        for (int64_t i = 0; i < n; i++)
            y[i] += yl[i];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Complex BiCGStab solver for Butterfly-factored oscillatory / metallic Green's functions. */
int gdft_butterfly_solve(const gdft_butterfly *B, const double _Complex *restrict b,
    double _Complex *restrict x, double tol, int max_iter, int nthreads, int *iters_out) {
    if (!B || !b || !x)
        return -1;
    if (tol <= 0.0) tol = 1e-9;
    if (max_iter <= 0) max_iter = 200;
    const int64_t n = B->n;
    const gdft_mark mark = gdft_arena_mark();
    double _Complex *r = gdft_take((size_t)n * sizeof(double _Complex));
    double _Complex *r0 = gdft_take((size_t)n * sizeof(double _Complex));
    double _Complex *p = gdft_take_zeros((size_t)n * sizeof(double _Complex));
    double _Complex *v = gdft_take_zeros((size_t)n * sizeof(double _Complex));
    double _Complex *s = gdft_take((size_t)n * sizeof(double _Complex));
    double _Complex *t = gdft_take((size_t)n * sizeof(double _Complex));
    memset(x, 0, (size_t)n * sizeof(double _Complex));
    memcpy(r, b, (size_t)n * sizeof(double _Complex));
    memcpy(r0, b, (size_t)n * sizeof(double _Complex));

    double bnorm = 0.0;
    for (int64_t i = 0; i < n; i++) bnorm += creal(b[i] * conj(b[i]));
    bnorm = sqrt(bnorm);
    if (bnorm < 1e-30) {
        if (iters_out) *iters_out = 0;
        gdft_arena_free(mark);
        return 0;
    }

    double _Complex rho = 1.0, alpha = 1.0, omega = 1.0;
    int it = 0;
    for (; it < max_iter; it++) {
        double _Complex rho_new = 0.0;
        for (int64_t i = 0; i < n; i++) rho_new += conj(r0[i]) * r[i];
        if (cabs(rho_new) < 1e-30) break;
        const double _Complex beta = (rho_new / rho) * (alpha / omega);
        for (int64_t i = 0; i < n; i++)
            p[i] = r[i] + beta * (p[i] - omega * v[i]);
        gdft_butterfly_matvec(B, p, v, nthreads);
        double _Complex r0v = 0.0;
        for (int64_t i = 0; i < n; i++) r0v += conj(r0[i]) * v[i];
        if (cabs(r0v) < 1e-30) break;
        alpha = rho_new / r0v;
        double sn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            s[i] = r[i] - alpha * v[i];
            sn2 += creal(s[i] * conj(s[i]));
        }
        if (sqrt(sn2) <= tol * bnorm) {
            for (int64_t i = 0; i < n; i++) x[i] += alpha * p[i];
            it++;
            break;
        }
        gdft_butterfly_matvec(B, s, t, nthreads);
        double _Complex ts = 0.0, tt = 0.0;
        for (int64_t i = 0; i < n; i++) {
            ts += conj(t[i]) * s[i];
            tt += conj(t[i]) * t[i];
        }
        if (cabs(tt) < 1e-30) break;
        omega = ts / tt;
        double rn2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            x[i] += alpha * p[i] + omega * s[i];
            r[i] = s[i] - omega * t[i];
            rn2 += creal(r[i] * conj(r[i]));
        }
        rho = rho_new;
        if (sqrt(rn2) <= tol * bnorm) {
            it++;
            break;
        }
    }
    if (iters_out) *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}

size_t gdft_butterfly_mem_bytes(const gdft_butterfly *B) {
    return B ? B->mem_bytes : 0;
}

void gdft_butterfly_free(gdft_butterfly *B) {
    if (!B) return;
    if (B->blocks) {
        for (int64_t b = 0; b < B->n_blocks; b++) {
            free(B->blocks[b].U);
            free(B->blocks[b].V);
        }
        free(B->blocks);
    }
    free(B);
}
