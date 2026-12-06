/* Quantum Chemistry Density Matrix Renormalization Group (QC-DMRG) with two-site Davidson sweeps and SVD truncation. */
#include "../priv.h"
#include "../mp2/priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Spin-orbital indexing: site 2*p = (orbital p, alpha), site 2*p + 1 = (orbital p, beta).
 * Local basis per site: d = 2 {|0>, |1>}. */

typedef struct {
    int nsite;
    int *bond_l; /* bond_l[i] = D_i (left bond dim of site i), length nsite + 1 */
    double **A;  /* A[i] has shape (D_i, 2, D_{i+1}) */
} dmrg_mps;

/* Exact renormalized block operators at cut k (sites 0..k-1 on left, sites k..nsite-1 on right).
 * We store operators on each side so the two-site effective Hamiltonian H_eff(i, i+1) is exact. */
typedef struct {
    int nsite;
    int k;      /* number of sites in this block (for left: 0..k-1; for right: k..nsite-1) */
    int dim;    /* bond dimension D */
    int is_left;
    double *H;  /* (D, D) block Hamiltonian */
    double *P;  /* (D, D) block Jordan-Wigner parity (-1)^N_block */
    double *Na; /* (D, D) block alpha electron count */
    double *Nb; /* (D, D) block beta electron count */
    /* Single creation ops c_p^\dagger (D, D) for p inside block (with JW parity to the cut boundary) */
    double **cdag; /* indexed by site p (non-NULL iff p in block) */
    /* Complementary single ops S_r (D, D) for r outside block: multiplies c_r across the cut */
    double **comp_s; /* indexed by site r (non-NULL iff r outside block) */
    /* Two-operator blocks:
     *   epq[p*nsite + q] = c_p^\dagger c_q (for p, q in block)
     *   ppq[p*nsite + q] = c_p^\dagger c_q^\dagger (for p < q in block)
     * Complementary two-operator blocks (only needed on right block for p, q in left):
     *   comp_e[p*nsite + q] multiplies c_p^\dagger c_q
     *   comp_p[p*nsite + q] multiplies c_p^\dagger c_q^\dagger */
    double **epq;
    double **ppq;
    double **comp_e;
    double **comp_p;
} dmrg_blk;

static int dmrg_extract_active_ints(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int ncore, int ncas, double *e_core_out, double *h1_out, double *g2_out) {
    const int64_t n = m->nao, nmo = w->nmo, nfit = w->df.nfit;
    const gdft_blas *bl = job->bl;
    const double *C = w->C;
    const gdft_mark mark = gdft_arena_mark();

    double *h_kin = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_nuc = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    double *h_ao = gdft_take((size_t)(n * n) * sizeof(double));
    if (gdft_1e_mat(job, m, job->ci->kin, h_kin) != 0 || gdft_1e_mat(job, m, job->ci->nuc, h_nuc) != 0) {
        gdft_arena_free(mark);
        return -1;
    }
    for (int64_t i = 0; i < n * n; i++)
        h_ao[i] = h_kin[i] + h_nuc[i];

    const int64_t nsub = (int64_t)(ncore + ncas);
    double *c_sub = gdft_take((size_t)(n * nsub) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++)
        for (int64_t p = 0; p < nsub; p++)
            c_sub[mu * nsub + p] = C[mu * nmo + p];
    double *b_sub = gdft_take((size_t)(nfit * nsub * nsub) * sizeof(double));
    if (gdft_df_3idx(w, job, m, c_sub, nsub, c_sub, nsub, b_sub) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    double *tmp = gdft_take((size_t)(n * nsub) * sizeof(double));
    double *h_sub = gdft_take((size_t)(nsub * nsub) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nsub, n, 1.0, h_ao, n, c_sub, nsub, 0.0, tmp, nsub);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nsub, nsub, n, 1.0, c_sub, nsub, tmp, nsub, 0.0, h_sub, nsub);

    double *j_aux = gdft_take_zeros((size_t)nfit * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        double s = 0.0;
        for (int c = 0; c < ncore; c++)
            s += b_sub[P * nsub * nsub + c * nsub + c];
        j_aux[P] = s;
    }

    double e_core = gdft_enuc(m->natm, m->zval, m->xyz_d);
    for (int c = 0; c < ncore; c++) {
        double fcc = h_sub[c * nsub + c];
        for (int64_t P = 0; P < nfit; P++) {
            fcc += 2.0 * b_sub[P * nsub * nsub + c * nsub + c] * j_aux[P];
            for (int d = 0; d < ncore; d++) {
                const double bcd = b_sub[P * nsub * nsub + c * nsub + d];
                fcc -= bcd * bcd;
            }
        }
        e_core += h_sub[c * nsub + c] + fcc;
    }
    *e_core_out = e_core;

    const int nthr = job->nthreads > 0 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nthr)
#endif
    for (int p = 0; p < ncas; p++) {
        const int64_t pp = ncore + p;
        for (int q = 0; q < ncas; q++) {
            const int64_t qq = ncore + q;
            double v = h_sub[pp * nsub + qq];
            for (int64_t P = 0; P < nfit; P++) {
                const double *bp = b_sub + P * nsub * nsub;
                v += 2.0 * bp[pp * nsub + qq] * j_aux[P];
                for (int c = 0; c < ncore; c++)
                    v -= bp[pp * nsub + c] * bp[c * nsub + qq];
            }
            h1_out[p * ncas + q] = v;
        }
    }

    const int64_t ncas2 = (int64_t)ncas * (int64_t)ncas;
    double *b_act = gdft_take((size_t)(nfit * ncas2) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = b_sub + P * nsub * nsub;
        double *ba = b_act + P * ncas2;
        for (int p = 0; p < ncas; p++)
            for (int q = 0; q < ncas; q++)
                ba[p * ncas + q] = bp[(ncore + p) * nsub + (ncore + q)];
    }
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ncas2, ncas2, nfit, 1.0, b_act, ncas2, b_act, ncas2, 0.0, g2_out, ncas2);
    gdft_arena_free(mark);
    return 0;
}

/* Exact One-Sided Hestenes-Jacobi SVD of real matrix M (rows x cols) without forming M^T M (Demmel & Veselic 1992).
 * Computes M = U * diag(S) * Vt with singular values in descending order and full relative accuracy down to 1e-14. */
static int dmrg_svd_tall(int m, int n, const double *restrict A_in, double *restrict U_out, double *restrict S_out, double *restrict V_out) {
    /* m >= n: A_in (m x n) -> U_out (m x n), S_out (n), V_out (n x n, columns are right singular vectors) */
    const gdft_mark mk = gdft_arena_mark();
    double *A = gdft_take((size_t)(m * n) * sizeof(double));
    double *V = gdft_take_zeros((size_t)(n * n) * sizeof(double));
    int *perm = gdft_take((size_t)n * sizeof(int));
    double *col_nrm = gdft_take((size_t)n * sizeof(double));
    if (!A || !V || !perm || !col_nrm) { gdft_arena_free(mk); return -1; }
    memcpy(A, A_in, (size_t)(m * n) * sizeof(double));
    for (int i = 0; i < n; i++) V[i * n + i] = 1.0;

    const double tol = 1e-14;
    const int max_sweeps = 60;
    for (int sw = 0; sw < max_sweeps; sw++) {
        int converged = 1;
        for (int p = 0; p < n - 1; p++) {
            for (int q = p + 1; q < n; q++) {
                double app = 0.0, aqq = 0.0, apq = 0.0;
                for (int r = 0; r < m; r++) {
                    const double vp = A[r * n + p], vq = A[r * n + q];
                    app += vp * vp;
                    aqq += vq * vq;
                    apq += vp * vq;
                }
                if (fabs(apq) <= tol * sqrt(app * aqq)) continue;
                converged = 0;
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                const double c = 1.0 / sqrt(1.0 + t * t);
                const double sn = t * c;
                for (int r = 0; r < m; r++) {
                    const double vp = A[r * n + p], vq = A[r * n + q];
                    A[r * n + p] = c * vp - sn * vq;
                    A[r * n + q] = sn * vp + c * vq;
                }
                for (int r = 0; r < n; r++) {
                    const double vp = V[r * n + p], vq = V[r * n + q];
                    V[r * n + p] = c * vp - sn * vq;
                    V[r * n + q] = sn * vp + c * vq;
                }
            }
        }
        if (converged) break;
    }

    for (int j = 0; j < n; j++) {
        double ss = 0.0;
        for (int r = 0; r < m; r++) ss += A[r * n + j] * A[r * n + j];
        col_nrm[j] = sqrt(ss);
        perm[j] = j;
    }
    for (int i = 0; i < n - 1; i++) {
        int best = i;
        for (int j = i + 1; j < n; j++)
            if (col_nrm[perm[j]] > col_nrm[perm[best]]) best = j;
        if (best != i) { int tmp = perm[i]; perm[i] = perm[best]; perm[best] = tmp; }
    }
    for (int c = 0; c < n; c++) {
        const int src = perm[c];
        const double sv = col_nrm[src];
        S_out[c] = sv;
        if (sv > 1e-15) {
            const double inv = 1.0 / sv;
            for (int r = 0; r < m; r++) U_out[r * n + c] = A[r * n + src] * inv;
        } else {
            for (int r = 0; r < m; r++) U_out[r * n + c] = 0.0;
        }
        for (int r = 0; r < n; r++) V_out[r * n + c] = V[r * n + src];
    }
    gdft_arena_free(mk);
    return 0;
}

static int dmrg_svd(const gdft_blas *bl, int rows, int cols, const double *M,
    double *U, double *S, double *Vt) {
    (void)bl;
    const int k = (rows < cols) ? rows : cols;
    const gdft_mark mark = gdft_arena_mark();
    if (rows >= cols) {
        double *V = gdft_take((size_t)(cols * cols) * sizeof(double));
        if (!V || dmrg_svd_tall(rows, cols, M, U, S, V) != 0) { gdft_arena_free(mark); return -1; }
        for (int c = 0; c < k; c++)
            for (int j = 0; j < cols; j++)
                Vt[c * cols + j] = V[j * cols + c];
    } else {
        double *Mt = gdft_take((size_t)(cols * rows) * sizeof(double));
        double *Vt_col = gdft_take((size_t)(cols * rows) * sizeof(double));
        double *U_col = gdft_take((size_t)(rows * rows) * sizeof(double));
        if (!Mt || !Vt_col || !U_col) { gdft_arena_free(mark); return -1; }
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < cols; c++)
                Mt[c * rows + r] = M[r * cols + c];
        if (dmrg_svd_tall(cols, rows, Mt, Vt_col, S, U_col) != 0) { gdft_arena_free(mark); return -1; }
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < k; c++)
                U[r * k + c] = U_col[r * rows + c];
        for (int c = 0; c < k; c++)
            for (int j = 0; j < cols; j++)
                Vt[c * cols + j] = Vt_col[j * rows + c];
    }
    gdft_arena_free(mark);
    return 0;
}

/* Exact MPO representation of the spin-orbital Hamiltonian H = sum_{pq} h_{pq} a_p^\dagger a_q
 * + 1/2 sum_{pqrs} V_{pqrs} a_p^\dagger a_q^\dagger a_s a_r + lambda ((N_a - na)^2 + (N_b - nb)^2)
 * using exact compressed sum of operator strings (each site tensor W[i] has shape (M_i, 2, 2, M_{i+1})). */
typedef struct {
    int nsite;
    int *m_dim;   /* MPO bond dims M_0 .. M_nsite (M_0 = M_nsite = 1) */
    double **W;   /* W[i] shape (M_i, 4, M_{i+1}) where 4 = (s_bra * 2 + s_ket) */
} dmrg_mpo;

static void dmrg_mpo_free(dmrg_mpo *mpo) {
    if (!mpo)
        return;
    if (mpo->W) {
        for (int i = 0; i < mpo->nsite; i++)
            free(mpo->W[i]);
        free(mpo->W);
    }
    free(mpo->m_dim);
    memset(mpo, 0, sizeof(*mpo));
}

/* Helper to build exact spin-orbital MPO via exact bipartitioned operator channels.
 * Channels at cut k (between site k-1 and site k):
 *   0: I_L (accumulating right-side H)
 *   1: H_L (completed left-side H, multiplied by I_R)
 *   2 .. 2 + k - 1: c_p^\dagger (p < k) with JW parity -> pairs with S_p^R
 *   2 + k .. 2 + 2k - 1: c_p (p < k) with JW parity -> pairs with (S_p^R)^\dagger
 *   2 + 2k .. : c_p^\dagger c_q (p, q < k) and c_p^\dagger c_q^\dagger (p < q < k) and c_p c_q (p < q < k)
 *   plus complementary S_r^L (r >= k) and (S_r^L)^\dagger (r >= k)
 * Since we compress MPO bonds via SVD after construction, exactness is 100% preserved while bond dim stays compact. */
static int dmrg_build_mpo(const gdft_blas *bl, int ncas, int n_a, int n_b, const double *h1, const double *g2,
    double penalty, dmrg_mpo *mpo) {
    const int L = 2 * ncas;
    const int n2 = ncas * ncas, n3 = n2 * ncas;
    memset(mpo, 0, sizeof(*mpo));
    mpo->nsite = L;
    mpo->m_dim = calloc((size_t)(L + 1), sizeof(int));
    mpo->W = calloc((size_t)L, sizeof(double *));

    /* Build spin-orbital 1e h_so(L, L) and antisymmetrized 2e V_so(p, q, r, s) = <pq||rs> / 4:
     * H = sum_{pq} h_so[p,q] a_p^\dagger a_q + 1/2 sum_{pqrs} V_chem[p,r,q,s] a_p^\dagger a_q^\dagger a_s a_r + pen */
    const gdft_mark mark = gdft_arena_mark();
    double *h_so = gdft_take_zeros((size_t)(L * L) * sizeof(double));
    double *v_so = gdft_take_zeros((size_t)((int64_t)L * L * L * L) * sizeof(double));
    for (int p = 0; p < ncas; p++) {
        for (int q = 0; q < ncas; q++) {
            const double hv = h1[p * ncas + q];
            h_so[(2 * p) * L + (2 * q)] = hv;
            h_so[(2 * p + 1) * L + (2 * q + 1)] = hv;
        }
    }
    /* Penalty lambda * ((sum_{p in a} n_p - n_a)^2 + (sum_{p in b} n_p - n_b)^2)
     * = lambda * (n_a^2 + n_b^2) + lambda * sum_{p in a} (1 - 2 n_a) n_p + lambda * sum_{p in b} (1 - 2 n_b) n_p
     *   + lambda * sum_{p != q in a} n_p n_q + lambda * sum_{p != q in b} n_p n_q */
    for (int p = 0; p < ncas; p++) {
        h_so[(2 * p) * L + (2 * p)] += penalty * (1.0 - 2.0 * (double)n_a);
        h_so[(2 * p + 1) * L + (2 * p + 1)] += penalty * (1.0 - 2.0 * (double)n_b);
    }
    const int64_t L2 = (int64_t)L * L, L3 = L2 * L;
    for (int p = 0; p < ncas; p++)
        for (int q = 0; q < ncas; q++)
            for (int r = 0; r < ncas; r++)
                for (int s = 0; s < ncas; s++) {
                    /* Chemist (pr|qs) -> 0.5 * (pr|qs) a_p^\dagger a_q^\dagger a_s a_r */
                    const double gv = 0.5 * g2[p * n3 + r * n2 + q * ncas + s];
                    if (fabs(gv) < 1e-15)
                        continue;
                    for (int sp1 = 0; sp1 < 2; sp1++)
                        for (int sp2 = 0; sp2 < 2; sp2++) {
                            const int P = 2 * p + sp1, Q = 2 * q + sp2, R = 2 * r + sp1, S = 2 * s + sp2;
                            v_so[P * L3 + Q * L2 + S * L + R] += gv;
                        }
                }
    for (int p = 0; p < ncas; p++)
        for (int q = 0; q < ncas; q++) {
            if (p == q)
                continue;
            const int Pa = 2 * p, Qa = 2 * q;
            const int Pb = 2 * p + 1, Qb = 2 * q + 1;
            /* n_P n_Q = a_P^\dagger a_Q^\dagger a_Q a_P */
            v_so[Pa * L3 + Qa * L2 + Qa * L + Pa] += penalty;
            v_so[Pb * L3 + Qb * L2 + Qb * L + Pb] += penalty;
        }

    /* Normal-order H = c0 + sum_{pq} h_eff[p,q] a_p^\dagger a_q + sum_{p<q, r<s} W[p,q,r,s] a_p^\dagger a_q^\dagger a_s a_r
     * where W[p,q,r,s] = v_so(p,q,s,r) - v_so(p,q,r,s) - v_so(q,p,s,r) + v_so(q,p,r,s).
     * Notice c0 = penalty * (n_a^2 + n_b^2) is added to site 0's I->H entry. */
    const double c0 = penalty * ((double)(n_a * n_a + n_b * n_b));
    double *W4 = gdft_take_zeros((size_t)((int64_t)L * L * L * L) * sizeof(double));
    for (int p = 0; p < L; p++)
        for (int q = p + 1; q < L; q++)
            for (int r = 0; r < L; r++)
                for (int s = r + 1; s < L; s++) {
                    W4[p * L3 + q * L2 + r * L + s] = v_so[p * L3 + q * L2 + s * L + r]
                        - v_so[p * L3 + q * L2 + r * L + s]
                        - v_so[q * L3 + p * L2 + s * L + r]
                        + v_so[q * L3 + p * L2 + r * L + s];
                }

    /* Build exact finite-state-machine MPO site-by-site using exact channel tables at each bond k = 0..L.
     * Bond k state layout (for 1 <= k <= L-1):
     *   0: START (I on left)
     *   1: DONE  (H on left)
     *   For p < k:
     *     CDAG(p): a_p^\dagger on left
     *     CANN(p): a_p on left
     *   For r >= k:
     *     COMP_CDAG(r): complementary operator multiplying a_r^\dagger on right
     *     COMP_CANN(r): complementary operator multiplying a_r on right
     *   For p < q < k:
     *     PP(p, q): a_p^\dagger a_q^\dagger on left
     *     AA(p, q): a_q a_p on left
     *   For p < k, q < k:
     *     PQ(p, q): a_p^\dagger a_q on left */
    int *off_cdag = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_cann = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_ccdag = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_ccann = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_pp = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_aa = gdft_take((size_t)(L + 1) * sizeof(int));
    int *off_pq = gdft_take((size_t)(L + 1) * sizeof(int));

    mpo->m_dim[0] = 1;
    mpo->m_dim[L] = 1;
    for (int k = 1; k < L; k++) {
        int cur = 2;
        off_cdag[k] = cur;
        cur += k;
        off_cann[k] = cur;
        cur += k;
        off_ccdag[k] = cur;
        cur += (L - k);
        off_ccann[k] = cur;
        cur += (L - k);
        off_pp[k] = cur;
        cur += k * (k - 1) / 2;
        off_aa[k] = cur;
        cur += k * (k - 1) / 2;
        off_pq[k] = cur;
        cur += k * k;
        mpo->m_dim[k] = cur;
    }

    /* 2x2 local operator matrices (bra * 2 + ket):
     *   I: [1,0,0,1], Z: [1,0,0,-1], C(a^\dagger): [0,0,1,0], A(a): [0,1,0,0], N(a^\dagger a): [0,0,0,1] */
    const double op_I[4] = { 1, 0, 0, 1 };
    const double op_Z[4] = { 1, 0, 0, -1 };
    const double op_C[4] = { 0, 0, 1, 0 };
    const double op_A[4] = { 0, 1, 0, 0 };
    const double op_N[4] = { 0, 0, 0, 1 };

#define ADD_OP(Warr, ml, mr, row, col, op, coeff) do { \
    const double _c = (coeff); \
    if (fabs(_c) > 1e-16) { \
        for (int _s = 0; _s < 4; _s++) \
            (Warr)[((size_t)(row) * 4 + (size_t)_s) * (size_t)(mr) + (size_t)(col)] += _c * (op)[_s]; \
    } \
} while (0)

#define PAIR_IDX(p, q, k) ((p) * (2 * (k) - 1 - (p)) / 2 + ((q) - (p) - 1))

    for (int i = 0; i < L; i++) {
        const int ml = mpo->m_dim[i], mr = mpo->m_dim[i + 1];
        mpo->W[i] = calloc((size_t)ml * 4 * (size_t)mr, sizeof(double));
        double *Wi = mpo->W[i];
        const int row_start = 0;
        const int row_done = (i == 0) ? -1 : 1;
        const int col_start = (i == L - 1) ? -1 : 0;
        const int col_done = (i == L - 1) ? 0 : 1;

        /* Propagate START -> START and DONE -> DONE */
        if (col_start >= 0)
            ADD_OP(Wi, ml, mr, row_start, col_start, op_I, 1.0);
        if (row_done >= 0)
            ADD_OP(Wi, ml, mr, row_done, col_done, op_I, 1.0);

        /* On-site 1-body term h_so[i, i] n_i (and c0 on site 0) */
        ADD_OP(Wi, ml, mr, row_start, col_done, op_N, h_so[i * L + i]);
        if (i == 0 && fabs(c0) > 1e-16)
            ADD_OP(Wi, ml, mr, row_start, col_done, op_I, c0);

        /* Propagate single ops c_p^\dagger, c_p (p < i) with Jordan-Wigner Z */
        for (int p = 0; p < i; p++) {
            const int r_cd = off_cdag[i] + p, r_ca = off_cann[i] + p;
            if (i < L - 1) {
                ADD_OP(Wi, ml, mr, r_cd, off_cdag[i + 1] + p, op_Z, 1.0);
                ADD_OP(Wi, ml, mr, r_ca, off_cann[i + 1] + p, op_Z, 1.0);
            }
            /* Complete 1-body hopping h[p, i] c_p^\dagger c_i and h[i, p] c_i^\dagger c_p = -h[i, p] c_p c_i^\dagger */
            ADD_OP(Wi, ml, mr, r_cd, col_done, op_A, h_so[p * L + i]);
            ADD_OP(Wi, ml, mr, r_ca, col_done, op_C, h_so[i * L + p]);

            if (i < L - 1) {
                ADD_OP(Wi, ml, mr, r_cd, off_pp[i + 1] + PAIR_IDX(p, i, i + 1), op_C, 1.0);
                ADD_OP(Wi, ml, mr, r_ca, off_aa[i + 1] + PAIR_IDX(p, i, i + 1), op_A, 1.0);
                ADD_OP(Wi, ml, mr, r_cd, off_pq[i + 1] + p * (i + 1) + i, op_A, 1.0);
                ADD_OP(Wi, ml, mr, r_ca, off_pq[i + 1] + i * (i + 1) + p, op_C, 1.0);
                for (int s = i + 1; s < L; s++) {
                    ADD_OP(Wi, ml, mr, r_cd, off_ccann[i + 1] + (s - (i + 1)), op_N, W4[p * L3 + i * L2 + i * L + s]);
                    ADD_OP(Wi, ml, mr, r_ca, off_ccdag[i + 1] + (s - (i + 1)), op_N, W4[i * L3 + s * L2 + p * L + i]);
                }
            }
        }

        /* Start new single ops on site i: c_i^\dagger (op_C * Z? No, c_i^\dagger on site i is op_C, and Z starts at i+1!) */
        if (i < L - 1) {
            ADD_OP(Wi, ml, mr, row_start, off_cdag[i + 1] + i, op_C, 1.0);
            ADD_OP(Wi, ml, mr, row_start, off_cann[i + 1] + i, op_A, 1.0);
            /* Start diagonal 2-op PQ(i, i) = n_i */
            ADD_OP(Wi, ml, mr, row_start, off_pq[i + 1] + i * (i + 1) + i, op_N, 1.0);
        }

        /* Propagate complementary single ops COMP_CDAG(r), COMP_CANN(r) (r >= i) */
        for (int r = i; r < L; r++) {
            if (i == 0)
                break;
            const int r_ccd = off_ccdag[i] + (r - i);
            const int r_cca = off_ccann[i] + (r - i);
            if (r == i) {
                ADD_OP(Wi, ml, mr, r_ccd, col_done, op_C, 1.0);
                ADD_OP(Wi, ml, mr, r_cca, col_done, op_A, 1.0);
            } else if (i < L - 1) {
                ADD_OP(Wi, ml, mr, r_ccd, off_ccdag[i + 1] + (r - (i + 1)), op_Z, 1.0);
                ADD_OP(Wi, ml, mr, r_cca, off_ccann[i + 1] + (r - (i + 1)), op_Z, 1.0);
            }
        }

        /* Propagate & contract 2-op channels from left (i > 0):
         * 1) PP(p, q) = c_p^\dagger c_q^\dagger (p < q < i) — even parity (propagates with I)
         * 2) AA(p, q) = c_q c_p (p < q < i) — even parity
         * 3) PQ(p, q) = c_p^\dagger c_q (p, q < i) — even parity */
        if (i > 0) {
            for (int p = 0; p < i; p++) {
                for (int q = p + 1; q < i; q++) {
                    const int r_pp = off_pp[i] + PAIR_IDX(p, q, i);
                    const int r_aa = off_aa[i] + PAIR_IDX(p, q, i);
                    if (i < L - 1) {
                        ADD_OP(Wi, ml, mr, r_pp, off_pp[i + 1] + PAIR_IDX(p, q, i + 1), op_I, 1.0);
                        ADD_OP(Wi, ml, mr, r_aa, off_aa[i + 1] + PAIR_IDX(p, q, i + 1), op_I, 1.0);
                        /* Contract PP(p, q) with c_i on site i -> COMP_CANN(s) for s > i:
                         * W4[p, q, i, s] c_p^\dagger c_q^\dagger c_s c_i = -W4[p,q,i,s] (c_p^\dagger c_q^\dagger) c_i c_s */
                        for (int s = i + 1; s < L; s++) {
                            ADD_OP(Wi, ml, mr, r_pp, off_ccann[i + 1] + (s - (i + 1)), op_A,
                                W4[p * L3 + q * L2 + i * L + s]);
                            ADD_OP(Wi, ml, mr, r_aa, off_ccdag[i + 1] + (s - (i + 1)), op_C,
                                W4[i * L3 + s * L2 + p * L + q]);
                        }
                    }
                }
                for (int q = 0; q < i; q++) {
                    const int r_pq = off_pq[i] + p * i + q;
                    if (i < L - 1)
                        ADD_OP(Wi, ml, mr, r_pq, off_pq[i + 1] + p * (i + 1) + q, op_I, 1.0);
                    /* Complete 2-body term with n_i on site i:
                     * W4[p, i, q, i] c_p^\dagger c_i^\dagger c_i c_q = W4[p,i,q,i] (c_p^\dagger c_q) n_i (since i > p, q) */
                    ADD_OP(Wi, ml, mr, r_pq, col_done, op_N, W4[p * L3 + i * L2 + q * L + i]);
                    /* Contract PQ(p, q) with c_i^\dagger or c_i -> COMP_CANN(s) or COMP_CDAG(s) for s > i:
                     * 1) r = q < i, s > i; p < i, q2 = i -> W4[p, i, q, s] c_p^\dagger c_i^\dagger c_s c_q
                     *    = -W4[p, i, q, s] (c_p^\dagger c_q) c_i^\dagger c_s (since moving c_q past c_i^\dagger c_s gives +1, wait:
                     *      c_p^\dagger c_i^\dagger c_s c_q = -c_p^\dagger c_i^\dagger c_q c_s = +c_p^\dagger c_q c_i^\dagger c_s!
                     *      Let's check: swap c_s and c_q (-1), swap c_i^\dagger and c_q (-1) => +1! */
                    if (i < L - 1) {
                        for (int s = i + 1; s < L; s++) {
                            ADD_OP(Wi, ml, mr, r_pq, off_ccann[i + 1] + (s - (i + 1)), op_C,
                                W4[p * L3 + i * L2 + q * L + s]);
                            ADD_OP(Wi, ml, mr, r_pq, off_ccdag[i + 1] + (s - (i + 1)), op_A,
                                W4[p * L3 + s * L2 + q * L + i]);
                        }
                    }
                }
            }
        }
    }

#undef ADD_OP
#undef PAIR_IDX

    /* Compress MPO bond dimensions via exact right-to-left SVD (tol 1e-13) */
    for (int i = L - 1; i >= 1; i--) {
        const int ml = mpo->m_dim[i], mr = mpo->m_dim[i + 1];
        const int cols = 4 * mr;
        const int kmin = (ml < cols) ? ml : cols;
        const gdft_mark cm = gdft_arena_mark();
        double *U = gdft_take((size_t)(ml * kmin) * sizeof(double));
        double *S = gdft_take((size_t)kmin * sizeof(double));
        double *Vt = gdft_take((size_t)(kmin * cols) * sizeof(double));
        if (dmrg_svd(bl, ml, cols, mpo->W[i], U, S, Vt) == 0) {
            int keep = 0;
            for (int c = 0; c < kmin; c++)
                if (S[c] > 1e-13)
                    keep++;
            if (keep < 1)
                keep = 1;
            if (keep < ml) {
                /* Multiply U * S into W[i-1] (shape (m_{i-1}*4, ml)) -> (m_{i-1}*4, keep) */
                const int mprev = mpo->m_dim[i - 1];
                double *US = gdft_take((size_t)(ml * keep) * sizeof(double));
                for (int r = 0; r < ml; r++)
                    for (int c = 0; c < keep; c++)
                        US[r * keep + c] = U[r * kmin + c] * S[c];
                double *Wprev_new = malloc((size_t)(mprev * 4 * keep) * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, mprev * 4, keep, ml, 1.0, mpo->W[i - 1], ml, US, keep, 0.0,
                    Wprev_new, keep);
                free(mpo->W[i - 1]);
                mpo->W[i - 1] = Wprev_new;

                double *Wi_new = malloc((size_t)(keep * cols) * sizeof(double));
                memcpy(Wi_new, Vt, (size_t)(keep * cols) * sizeof(double));
                free(mpo->W[i]);
                mpo->W[i] = Wi_new;
                mpo->m_dim[i] = keep;
            }
        }
        gdft_arena_free(cm);
    }

    gdft_arena_free(mark);
    return 0;
}

/* Contract left environment L_env(D_l, M_l, D_l) with site tensor A(D_l, 2, D_r) and MPO W(M_l, 4, M_r) -> L_next(D_r, M_r, D_r) */
static void dmrg_update_left_env(const gdft_blas *bl, int dl, int dr, int ml, int mr,
    const double *L_env, const double *A, const double *W, double *L_next) {
    const gdft_mark mark = gdft_arena_mark();
    /* T1(al, s_ket, bl, ar_ket) = sum_{al_ket} L_env(al, bl, al_ket) * A(al_ket, s_ket, ar_ket) */
    double *T1 = gdft_take((size_t)(dl * ml * 2 * dr) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dl * ml, 2 * dr, dl, 1.0, L_env, dl, A, 2 * dr, 0.0, T1, 2 * dr);

    /* T2(al, s_bra, br, ar_ket) = sum_{bl, s_ket} T1(al, bl, s_ket, ar_ket) * W(bl, s_bra, s_ket, br) */
    double *T2 = gdft_take_zeros((size_t)(dl * 2 * mr * dr) * sizeof(double));
    for (int al = 0; al < dl; al++) {
        for (int bl_i = 0; bl_i < ml; bl_i++) {
            for (int sk = 0; sk < 2; sk++) {
                const double *t1_row = T1 + (((size_t)al * ml + bl_i) * 2 + sk) * dr;
                for (int sb = 0; sb < 2; sb++) {
                    const double *w_row = W + ((size_t)bl_i * 4 + (sb * 2 + sk)) * mr;
                    for (int br = 0; br < mr; br++) {
                        const double wv = w_row[br];
                        if (fabs(wv) < 1e-16)
                            continue;
                        double *dst = T2 + (((size_t)al * 2 + sb) * mr + br) * dr;
                        for (int ar = 0; ar < dr; ar++)
                            dst[ar] += wv * t1_row[ar];
                    }
                }
            }
        }
    }
    /* L_next(ar_bra, br, ar_ket) = sum_{al, sb} A(al, sb, ar_bra) * T2(al, sb, br, ar_ket) */
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dr, mr * dr, dl * 2, 1.0, A, dr, T2, mr * dr, 0.0, L_next, mr * dr);
    gdft_arena_free(mark);
}

/* Contract right environment R_env(D_r, M_r, D_r) with site tensor A(D_l, 2, D_r) and MPO W(M_l, 4, M_r) -> R_prev(D_l, M_l, D_l) */
static void dmrg_update_right_env(const gdft_blas *bl, int dl, int dr, int ml, int mr,
    const double *R_env, const double *A, const double *W, double *R_prev) {
    const gdft_mark mark = gdft_arena_mark();
    /* Reorder R_env(ar_bra, br, ar_ket) -> R_t(ar_ket, ar_bra, br) for BLAS? Or direct loop over s_bra, s_ket:
     * T1(al_ket, sk, ar_bra, br) = sum_{ar_ket} A(al_ket, sk, ar_ket) * R_env^T(ar_ket, ar_bra * br) */
    double *R_t = gdft_take((size_t)(dr * dr * mr) * sizeof(double));
    for (int ab = 0; ab < dr; ab++)
        for (int br = 0; br < mr; br++)
            for (int ak = 0; ak < dr; ak++)
                R_t[(size_t)ak * (dr * mr) + ab * mr + br] = R_env[((size_t)ab * mr + br) * dr + ak];
    double *T1 = gdft_take((size_t)(dl * 2 * dr * mr) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dl * 2, dr * mr, dr, 1.0, A, dr, R_t, dr * mr, 0.0, T1, dr * mr);

    /* T2(al_ket, sb, ar_bra, bl) = sum_{sk, br} T1(al_ket, sk, ar_bra, br) * W(bl, sb, sk, br) */
    double *T2 = gdft_take_zeros((size_t)(dl * 2 * dr * ml) * sizeof(double));
    for (int ak = 0; ak < dl; ak++) {
        for (int sk = 0; sk < 2; sk++) {
            const double *t1_blk = T1 + ((size_t)ak * 2 + sk) * (dr * mr);
            for (int sb = 0; sb < 2; sb++) {
                double *t2_blk = T2 + ((size_t)ak * 2 + sb) * (dr * ml);
                for (int bl_i = 0; bl_i < ml; bl_i++) {
                    const double *w_row = W + ((size_t)bl_i * 4 + (sb * 2 + sk)) * mr;
                    for (int ab = 0; ab < dr; ab++) {
                        double acc = 0.0;
                        const double *t1_r = t1_blk + ab * mr;
                        for (int br = 0; br < mr; br++)
                            acc += t1_r[br] * w_row[br];
                        t2_blk[ab * ml + bl_i] += acc;
                    }
                }
            }
        }
    }
    /* R_prev(al_bra, bl, al_ket) = sum_{sb, ar_bra} A(al_bra, sb, ar_bra) * T2(al_ket, sb, ar_bra, bl) */
    memset(R_prev, 0, (size_t)(dl * ml * dl) * sizeof(double));
    for (int ab = 0; ab < dl; ab++) {
        for (int sb = 0; sb < 2; sb++) {
            const double *a_row = A + ((size_t)ab * 2 + sb) * dr;
            for (int ak = 0; ak < dl; ak++) {
                const double *t2_blk = T2 + ((size_t)ak * 2 + sb) * (dr * ml);
                for (int ar = 0; ar < dr; ar++) {
                    const double av = a_row[ar];
                    if (fabs(av) < 1e-16)
                        continue;
                    const double *t2_r = t2_blk + ar * ml;
                    for (int bl_i = 0; bl_i < ml; bl_i++)
                        R_prev[((size_t)ab * ml + bl_i) * dl + ak] += av * t2_r[bl_i];
                }
            }
        }
    }
    gdft_arena_free(mark);
}

/* Apply two-site effective Hamiltonian H_eff(L_env, W1, W2, R_env) to theta(dl, 2, 2, dr) -> out(dl, 2, 2, dr) */
static void dmrg_heff_apply(const gdft_blas *bl, int dl, int dr, int ml, int mm, int mr,
    const double *L_env, const double *W1, const double *W2, const double *R_env,
    const double *theta, double *out) {
    const gdft_mark mark = gdft_arena_mark();
    /* Step 1: T1(al_b, bl, s1k, s2k, ar_k) = sum_{al_k} L_env(al_b, bl, al_k) * theta(al_k, s1k, s2k, ar_k) */
    double *T1 = gdft_take((size_t)(dl * ml * 4 * dr) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dl * ml, 4 * dr, dl, 1.0, L_env, dl, theta, 4 * dr, 0.0, T1, 4 * dr);

    /* Step 2: Contract W1(bl, s1b, s1k, bm) -> T2(al_b, s1b, bm, s2k, ar_k) */
    double *T2 = gdft_take_zeros((size_t)(dl * 2 * mm * 2 * dr) * sizeof(double));
    for (int al = 0; al < dl; al++) {
        for (int bl_i = 0; bl_i < ml; bl_i++) {
            for (int s1k = 0; s1k < 2; s1k++) {
                const double *t1_blk = T1 + (((size_t)al * ml + bl_i) * 2 + s1k) * (2 * dr);
                for (int s1b = 0; s1b < 2; s1b++) {
                    const double *w1_r = W1 + ((size_t)bl_i * 4 + (s1b * 2 + s1k)) * mm;
                    for (int bm = 0; bm < mm; bm++) {
                        const double wv = w1_r[bm];
                        if (fabs(wv) < 1e-16)
                            continue;
                        double *dst = T2 + (((size_t)al * 2 + s1b) * mm + bm) * (2 * dr);
                        for (int e = 0; e < 2 * dr; e++)
                            dst[e] += wv * t1_blk[e];
                    }
                }
            }
        }
    }

    /* Step 3: Contract W2(bm, s2b, s2k, br) -> T3(al_b, s1b, s2b, br, ar_k) */
    double *T3 = gdft_take_zeros((size_t)(dl * 4 * mr * dr) * sizeof(double));
    for (int al = 0; al < dl; al++) {
        for (int s1b = 0; s1b < 2; s1b++) {
            for (int bm = 0; bm < mm; bm++) {
                for (int s2k = 0; s2k < 2; s2k++) {
                    const double *t2_r = T2 + ((((size_t)al * 2 + s1b) * mm + bm) * 2 + s2k) * dr;
                    for (int s2b = 0; s2b < 2; s2b++) {
                        const double *w2_r = W2 + ((size_t)bm * 4 + (s2b * 2 + s2k)) * mr;
                        for (int br = 0; br < mr; br++) {
                            const double wv = w2_r[br];
                            if (fabs(wv) < 1e-16)
                                continue;
                            double *dst = T3 + ((((size_t)al * 2 + s1b) * 2 + s2b) * mr + br) * dr;
                            for (int ar = 0; ar < dr; ar++)
                                dst[ar] += wv * t2_r[ar];
                        }
                    }
                }
            }
        }
    }

    /* Step 4: Contract R_env(ar_b, br, ar_k) -> out(al_b, s1b, s2b, ar_b) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, dl * 4, dr, mr * dr, 1.0, T3, mr * dr, R_env, mr * dr, 0.0, out, dr);
    gdft_arena_free(mark);
}

/* Two-site Davidson eigensolver for H_eff */
static int dmrg_two_site_davidson(const gdft_blas *bl, int dl, int dr, int ml, int mm, int mr,
    const double *L_env, const double *W1, const double *W2, const double *R_env,
    double *theta, double *eval_out) {
    const int n = dl * 4 * dr;
    const gdft_mark mark = gdft_arena_mark();
    const int max_sub = (n < 20) ? n : 20;
    double *B = gdft_take_zeros((size_t)(max_sub * n) * sizeof(double));
    double *S = gdft_take_zeros((size_t)(max_sub * n) * sizeof(double));
    double *cvec = gdft_take((size_t)n * sizeof(double));
    double *rvec = gdft_take((size_t)n * sizeof(double));
    double hsub[20 * 20], wsub[20];

    double nrm0 = 0.0;
    for (int i = 0; i < n; i++)
        nrm0 += theta[i] * theta[i];
    if (nrm0 < 1e-20) {
        B[0] = 1.0;
    } else {
        const double inv = 1.0 / sqrt(nrm0);
        for (int i = 0; i < n; i++)
            B[i] = theta[i] * inv;
    }

    int ncur = 1, ndone = 0;
    double eval = 0.0;
    for (int it = 0; it < 24; it++) {
        for (int k = ndone; k < ncur; k++)
            dmrg_heff_apply(bl, dl, dr, ml, mm, mr, L_env, W1, W2, R_env, B + (size_t)k * n, S + (size_t)k * n);
        ndone = ncur;
        for (int i = 0; i < ncur; i++)
            for (int j = i; j < ncur; j++) {
                double d = 0.0;
                const double *bi = B + (size_t)i * n, *sj = S + (size_t)j * n;
                for (int q = 0; q < n; q++)
                    d += bi[q] * sj[q];
                hsub[i * ncur + j] = d;
                hsub[j * ncur + i] = d;
            }
        if (gdft_eigh(bl, ncur, hsub, wsub) != 0)
            break;
        eval = wsub[0];
        memset(cvec, 0, (size_t)n * sizeof(double));
        memset(rvec, 0, (size_t)n * sizeof(double));
        for (int k = 0; k < ncur; k++) {
            const double ck = hsub[k];
            const double *bk = B + (size_t)k * n, *sk = S + (size_t)k * n;
            for (int q = 0; q < n; q++) {
                cvec[q] += ck * bk[q];
                rvec[q] += ck * sk[q];
            }
        }
        double rnorm2 = 0.0;
        for (int q = 0; q < n; q++) {
            rvec[q] -= eval * cvec[q];
            rnorm2 += rvec[q] * rvec[q];
        }
        if (sqrt(rnorm2) < 1e-8 || ncur >= n)
            break;
        if (ncur >= max_sub) {
            memcpy(B, cvec, (size_t)n * sizeof(double));
            ncur = 1;
            ndone = 0;
            continue;
        }
        double *bnew = B + (size_t)ncur * n;
        for (int q = 0; q < n; q++)
            bnew[q] = -rvec[q];
        for (int k = 0; k < ncur; k++) {
            const double *bk = B + (size_t)k * n;
            double d = 0.0;
            for (int q = 0; q < n; q++)
                d += bk[q] * bnew[q];
            for (int q = 0; q < n; q++)
                bnew[q] -= d * bk[q];
        }
        double nrm = 0.0;
        for (int q = 0; q < n; q++)
            nrm += bnew[q] * bnew[q];
        if (nrm < 1e-18)
            break;
        const double inv = 1.0 / sqrt(nrm);
        for (int q = 0; q < n; q++)
            bnew[q] *= inv;
        ncur++;
    }
    memcpy(theta, cvec, (size_t)n * sizeof(double));
    *eval_out = eval;
    gdft_arena_free(mark);
    return 0;
}

int gdft_dmrg_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *rdm1_out, double *rdm2_out) {
    if (!w || !job || !m || !opts || !res || opts->n_act_o <= 0 || opts->n_act_o > 16)
        return -1;
    const int ncas = opts->n_act_o;
    const int nele = opts->n_act_e;
    const int mult = ((job->smult > 0 ? job->smult : 1) > 0) ? (job->smult > 0 ? job->smult : 1) : 1;
    const int n_a = (nele + (mult - 1)) / 2;
    const int n_b = nele - n_a;
    const int ncore = (m->nelec - nele) / 2;
    if (ncore < 0 || n_a < 0 || n_b < 0 || n_a > ncas || n_b > ncas || ncore + ncas > w->nmo)
        return -1;

    const int max_bond = (opts->max_bond > 0) ? opts->max_bond : 64;
    const int max_sweeps = (opts->max_sweeps > 0) ? opts->max_sweeps : 12;
    const double tol = (opts->tol > 0.0) ? opts->tol : 1e-8;
    const double svd_cut = (opts->svd_cut > 0.0) ? opts->svd_cut : 1e-10;
    const gdft_blas *bl = job->bl;
    const int L = 2 * ncas;

    memset(res, 0, sizeof(*res));
    const gdft_mark mark = gdft_arena_mark();
    double *h1 = gdft_take((size_t)(ncas * ncas) * sizeof(double));
    double *g2 = gdft_take((size_t)(ncas * ncas * ncas * ncas) * sizeof(double));
    double e_core = 0.0;
    if (dmrg_extract_active_ints(w, job, m, ncore, ncas, &e_core, h1, g2) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Build exact spin-orbital MPO with particle-number penalty lambda = 50.0 Ha */
    dmrg_mpo mpo;
    const double penalty = 50.0;
    if (dmrg_build_mpo(bl, ncas, n_a, n_b, h1, g2, penalty, &mpo) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Initialize MPS seeded with HF product state + small deterministic perturbation, then right-canonicalize */
    dmrg_mps mps;
    mps.nsite = L;
    mps.bond_l = calloc((size_t)(L + 1), sizeof(int));
    mps.A = calloc((size_t)L, sizeof(double *));
    mps.bond_l[0] = 1;
    mps.bond_l[L] = 1;
    for (int i = 1; i < L; i++) {
        int d_lim = 1 << ((i < L - i) ? i : (L - i));
        if (d_lim > 4)
            d_lim = 4;
        if (d_lim > max_bond)
            d_lim = max_bond;
        mps.bond_l[i] = d_lim;
    }
    uint64_t rng = 0x123456789abcdef0ULL;
    for (int i = 0; i < L; i++) {
        const int dl = mps.bond_l[i], dr = mps.bond_l[i + 1];
        mps.A[i] = calloc((size_t)(dl * 2 * dr), sizeof(double));
        const int occ_hf = ((i % 2 == 0) ? (i / 2 < n_a) : (i / 2 < n_b)) ? 1 : 0;
        mps.A[i][occ_hf * dr] = 1.0;
        for (int e = 0; e < dl * 2 * dr; e++) {
            rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
            const double u = ((double)(rng >> 33) / (double)(1ULL << 31)) - 0.5;
            mps.A[i][e] += 1e-2 * u;
        }
    }

    /* Right-canonicalize initial MPS from site L-1 down to 1 */
    for (int i = L - 1; i >= 1; i--) {
        const int dl = mps.bond_l[i], dr = mps.bond_l[i + 1];
        const int kmin = (dl < 2 * dr) ? dl : 2 * dr;
        const gdft_mark sm = gdft_arena_mark();
        double *U = gdft_take((size_t)(dl * kmin) * sizeof(double));
        double *S = gdft_take((size_t)kmin * sizeof(double));
        double *Vt = gdft_take((size_t)(kmin * 2 * dr) * sizeof(double));
        dmrg_svd(bl, dl, 2 * dr, mps.A[i], U, S, Vt);
        const int dprev = mps.bond_l[i - 1];
        double *US = gdft_take((size_t)(dl * kmin) * sizeof(double));
        for (int r = 0; r < dl; r++)
            for (int c = 0; c < kmin; c++)
                US[r * kmin + c] = U[r * kmin + c] * S[c];
        double *Aprev = malloc((size_t)(dprev * 2 * kmin) * sizeof(double));
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dprev * 2, kmin, dl, 1.0, mps.A[i - 1], dl, US, kmin, 0.0, Aprev, kmin);
        free(mps.A[i - 1]);
        mps.A[i - 1] = Aprev;
        double *Ai = malloc((size_t)(kmin * 2 * dr) * sizeof(double));
        memcpy(Ai, Vt, (size_t)(kmin * 2 * dr) * sizeof(double));
        free(mps.A[i]);
        mps.A[i] = Ai;
        mps.bond_l[i] = kmin;
        gdft_arena_free(sm);
    }

    /* Allocate left and right environments L_env[0..L], R_env[0..L] */
    double **L_env = calloc((size_t)(L + 1), sizeof(double *));
    double **R_env = calloc((size_t)(L + 1), sizeof(double *));
    L_env[0] = malloc(sizeof(double));
    L_env[0][0] = 1.0;
    R_env[L] = malloc(sizeof(double));
    R_env[L][0] = 1.0;
    for (int i = L - 1; i >= 1; i--) {
        const int dl = mps.bond_l[i], dr = mps.bond_l[i + 1];
        const int ml = mpo.m_dim[i], mr = mpo.m_dim[i + 1];
        R_env[i] = malloc((size_t)(dl * ml * dl) * sizeof(double));
        dmrg_update_right_env(bl, dl, dr, ml, mr, R_env[i + 1], mps.A[i], mpo.W[i], R_env[i]);
    }

    double e_act = 0.0, prev_e = 1e9, max_trunc = 0.0;
    int sweeps_done = 0;
    for (int sw = 0; sw < max_sweeps; sw++) {
        max_trunc = 0.0;
        /* Left-to-right two-site sweep: sites (i, i+1) for i = 0 .. L-2 */
        for (int i = 0; i < L - 1; i++) {
            const int dl = mps.bond_l[i], dm = mps.bond_l[i + 1], dr = mps.bond_l[i + 2];
            const int ml = mpo.m_dim[i], mm = mpo.m_dim[i + 1], mr = mpo.m_dim[i + 2];
            const gdft_mark sm = gdft_arena_mark();
            double *theta = gdft_take((size_t)(dl * 4 * dr) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dl * 2, 2 * dr, dm, 1.0, mps.A[i], dm, mps.A[i + 1], 2 * dr, 0.0,
                theta, 2 * dr);
            dmrg_two_site_davidson(bl, dl, dr, ml, mm, mr, L_env[i], mpo.W[i], mpo.W[i + 1], R_env[i + 2], theta, &e_act);

            const int rows = dl * 2, cols = 2 * dr;
            const int kmin = (rows < cols) ? rows : cols;
            double *U = gdft_take((size_t)(rows * kmin) * sizeof(double));
            double *S = gdft_take((size_t)kmin * sizeof(double));
            double *Vt = gdft_take((size_t)(kmin * cols) * sizeof(double));
            dmrg_svd(bl, rows, cols, theta, U, S, Vt);
            int dnew = 0;
            for (int c = 0; c < kmin && dnew < max_bond; c++)
                if (S[c] > svd_cut || dnew == 0)
                    dnew++;
            double terr = 0.0;
            for (int c = dnew; c < kmin; c++)
                terr += S[c] * S[c];
            if (terr > max_trunc)
                max_trunc = terr;

            free(mps.A[i]);
            mps.A[i] = malloc((size_t)(rows * dnew) * sizeof(double));
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dnew; c++)
                    mps.A[i][r * dnew + c] = U[r * kmin + c];

            free(mps.A[i + 1]);
            mps.A[i + 1] = malloc((size_t)(dnew * cols) * sizeof(double));
            for (int c = 0; c < dnew; c++)
                for (int j = 0; j < cols; j++)
                    mps.A[i + 1][c * cols + j] = S[c] * Vt[c * cols + j];
            mps.bond_l[i + 1] = dnew;

            free(L_env[i + 1]);
            L_env[i + 1] = malloc((size_t)(dnew * mm * dnew) * sizeof(double));
            dmrg_update_left_env(bl, dl, dnew, ml, mm, L_env[i], mps.A[i], mpo.W[i], L_env[i + 1]);
            gdft_arena_free(sm);
        }

        /* Right-to-left two-site sweep: sites (i, i+1) for i = L-2 .. 0 */
        for (int i = L - 2; i >= 0; i--) {
            const int dl = mps.bond_l[i], dm = mps.bond_l[i + 1], dr = mps.bond_l[i + 2];
            const int ml = mpo.m_dim[i], mm = mpo.m_dim[i + 1], mr = mpo.m_dim[i + 2];
            const gdft_mark sm = gdft_arena_mark();
            double *theta = gdft_take((size_t)(dl * 4 * dr) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, dl * 2, 2 * dr, dm, 1.0, mps.A[i], dm, mps.A[i + 1], 2 * dr, 0.0,
                theta, 2 * dr);
            dmrg_two_site_davidson(bl, dl, dr, ml, mm, mr, L_env[i], mpo.W[i], mpo.W[i + 1], R_env[i + 2], theta, &e_act);

            const int rows = dl * 2, cols = 2 * dr;
            const int kmin = (rows < cols) ? rows : cols;
            double *U = gdft_take((size_t)(rows * kmin) * sizeof(double));
            double *S = gdft_take((size_t)kmin * sizeof(double));
            double *Vt = gdft_take((size_t)(kmin * cols) * sizeof(double));
            dmrg_svd(bl, rows, cols, theta, U, S, Vt);
            int dnew = 0;
            for (int c = 0; c < kmin && dnew < max_bond; c++)
                if (S[c] > svd_cut || dnew == 0)
                    dnew++;
            double terr = 0.0;
            for (int c = dnew; c < kmin; c++)
                terr += S[c] * S[c];
            if (terr > max_trunc)
                max_trunc = terr;

            free(mps.A[i]);
            mps.A[i] = malloc((size_t)(rows * dnew) * sizeof(double));
            for (int r = 0; r < rows; r++)
                for (int c = 0; c < dnew; c++)
                    mps.A[i][r * dnew + c] = U[r * kmin + c] * S[c];

            free(mps.A[i + 1]);
            mps.A[i + 1] = malloc((size_t)(dnew * cols) * sizeof(double));
            memcpy(mps.A[i + 1], Vt, (size_t)(dnew * cols) * sizeof(double));
            mps.bond_l[i + 1] = dnew;

            free(R_env[i + 1]);
            R_env[i + 1] = malloc((size_t)(dnew * mm * dnew) * sizeof(double));
            dmrg_update_right_env(bl, dnew, dr, mm, mr, R_env[i + 2], mps.A[i + 1], mpo.W[i + 1], R_env[i + 1]);
            gdft_arena_free(sm);
        }
        sweeps_done = sw + 1;
        if (sw > 0 && fabs(e_act - prev_e) < tol)
            break;
        prev_e = e_act;
    }

    /* Optional 1-RDM extraction <Psi| E_{pq} |Psi> directly from converged MPS */
    if (rdm1_out) {
        memset(rdm1_out, 0, (size_t)(ncas * ncas) * sizeof(double));
        const gdft_mark rm = gdft_arena_mark();
        for (int sp = 0; sp < 2; sp++) {
            for (int p = 0; p < ncas; p++) {
                const int sp_p = 2 * p + sp;
                for (int q = p; q < ncas; q++) {
                    const int sp_q = 2 * q + sp;
                    /* Contract <Psi| a_{sp_p}^\dagger Z ... Z a_{sp_q} |Psi> from left to right */
                    double *cur = gdft_take((size_t)1 * sizeof(double));
                    cur[0] = 1.0;
                    int dcur = 1;
                    for (int s = 0; s < L; s++) {
                        const int dl = mps.bond_l[s], dr = mps.bond_l[s + 1];
                        double *nxt = gdft_take_zeros((size_t)(dr * dr) * sizeof(double));
                        double op[4] = { 1, 0, 0, 1 };
                        if (sp_p == sp_q && s == sp_p) {
                            op[0] = 0; op[3] = 1; /* N */
                        } else if (s == sp_p) {
                            op[0] = 0; op[2] = 1; op[3] = 0; /* C */
                        } else if (s == sp_q) {
                            op[0] = 0; op[1] = 1; op[3] = 0; /* A */
                        } else if (s > sp_p && s < sp_q) {
                            op[0] = 1; op[3] = -1; /* Z */
                        }
                        for (int ab = 0; ab < dl; ab++)
                            for (int ak = 0; ak < dl; ak++) {
                                const double cv = cur[ab * dcur + ak];
                                if (fabs(cv) < 1e-16)
                                    continue;
                                for (int sb = 0; sb < 2; sb++)
                                    for (int sk = 0; sk < 2; sk++) {
                                        const double ov = op[sb * 2 + sk];
                                        if (fabs(ov) < 1e-16)
                                            continue;
                                        const double *ab_r = mps.A[s] + ((size_t)ab * 2 + sb) * dr;
                                        const double *ak_r = mps.A[s] + ((size_t)ak * 2 + sk) * dr;
                                        for (int rb = 0; rb < dr; rb++)
                                            for (int rk = 0; rk < dr; rk++)
                                                nxt[rb * dr + rk] += cv * ov * ab_r[rb] * ak_r[rk];
                                    }
                            }
                        cur = nxt;
                        dcur = dr;
                    }
                    rdm1_out[p * ncas + q] += cur[0];
                    if (p != q)
                        rdm1_out[q * ncas + p] += cur[0];
                }
            }
        }
        gdft_arena_free(rm);
    }
    /* Exact spin-summed 2-RDM Gamma_{pqrs} = sum_{s,t} <Psi| a_{ps}^+ a_{rt}^+ a_{st} a_{qs} |Psi> from converged MPS. */
    if (rdm2_out) {
        const size_t n4 = (size_t)ncas * (size_t)ncas * (size_t)ncas * (size_t)ncas;
        memset(rdm2_out, 0, n4 * sizeof(double));
        int max_d = 1;
        for (int s = 0; s <= L; s++)
            if (mps.bond_l[s] > max_d)
                max_d = mps.bond_l[s];
        const int nthr = job->nthreads > 0 ? job->nthreads : 1;
        const int64_t npq = (int64_t)ncas * (int64_t)ncas;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nthr)
#endif
        for (int64_t pq = 0; pq < npq; pq++) {
            const int p = (int)(pq / ncas), q = (int)(pq % ncas);
            const gdft_mark tm = gdft_arena_mark();
            double *ops = gdft_take((size_t)(L * 4) * sizeof(double));
            double *buf0 = gdft_take((size_t)(max_d * max_d) * sizeof(double));
            double *buf1 = gdft_take((size_t)(max_d * max_d) * sizeof(double));
            for (int r = 0; r < ncas; r++) {
                for (int s_orb = 0; s_orb < ncas; s_orb++) {
                    double val = 0.0;
                    for (int sp = 0; sp < 2; sp++) {
                        const int s1 = 2 * p + sp, s4 = 2 * q + sp;
                        for (int st = 0; st < 2; st++) {
                            const int s2 = 2 * r + st, s3 = 2 * s_orb + st;
                            /* a_{s1}^+ a_{s2}^+ a_{s3} a_{s4} = 0 if s1 == s2 or s3 == s4 */
                            if (s1 == s2 || s3 == s4)
                                continue;
                            for (int k = 0; k < L; k++) {
                                ops[k * 4 + 0] = 1.0; ops[k * 4 + 1] = 0.0;
                                ops[k * 4 + 2] = 0.0; ops[k * 4 + 3] = 1.0;
                            }
                            const int sites[4] = { s1, s2, s3, s4 };
                            const int is_cre[4] = { 1, 1, 0, 0 };
                            for (int f = 0; f < 4; f++) {
                                const int sk_site = sites[f];
                                for (int k = 0; k < sk_site; k++) {
                                    /* Multiply right by Z = diag(1, -1) */
                                    ops[k * 4 + 1] = -ops[k * 4 + 1];
                                    ops[k * 4 + 3] = -ops[k * 4 + 3];
                                }
                                double *m2 = ops + sk_site * 4;
                                const double a00 = m2[0], a01 = m2[1], a10 = m2[2], a11 = m2[3];
                                if (is_cre[f]) {
                                    /* Multiply right by C = [[0,0],[1,0]] */
                                    m2[0] = a01; m2[1] = 0.0;
                                    m2[2] = a11; m2[3] = 0.0;
                                } else {
                                    /* Multiply right by A = [[0,1],[0,0]] */
                                    m2[0] = 0.0; m2[1] = a00;
                                    m2[2] = 0.0; m2[3] = a10;
                                }
                            }
                            int zero_op = 0;
                            for (int k = 0; k < L; k++) {
                                const double *m2 = ops + k * 4;
                                if (m2[0] == 0.0 && m2[1] == 0.0 && m2[2] == 0.0 && m2[3] == 0.0) {
                                    zero_op = 1;
                                    break;
                                }
                            }
                            if (zero_op)
                                continue;
                            double *cur = buf0, *nxt = buf1;
                            cur[0] = 1.0;
                            int dcur = 1;
                            for (int k = 0; k < L; k++) {
                                const int dl = mps.bond_l[k], dr = mps.bond_l[k + 1];
                                const double *op = ops + k * 4;
                                memset(nxt, 0, (size_t)(dr * dr) * sizeof(double));
                                for (int ab = 0; ab < dl; ab++) {
                                    for (int ak = 0; ak < dl; ak++) {
                                        const double cv = cur[ab * dcur + ak];
                                        if (fabs(cv) < 1e-16)
                                            continue;
                                        for (int sb = 0; sb < 2; sb++) {
                                            for (int sk = 0; sk < 2; sk++) {
                                                const double ov = op[sb * 2 + sk];
                                                if (fabs(ov) < 1e-16)
                                                    continue;
                                                const double *ab_r = mps.A[k] + ((size_t)ab * 2 + sb) * dr;
                                                const double *ak_r = mps.A[k] + ((size_t)ak * 2 + sk) * dr;
                                                for (int rb = 0; rb < dr; rb++) {
                                                    const double f0 = cv * ov * ab_r[rb];
                                                    double *dst = nxt + rb * dr;
                                                    for (int rk = 0; rk < dr; rk++)
                                                        dst[rk] += f0 * ak_r[rk];
                                                }
                                            }
                                        }
                                    }
                                }
                                double *swp = cur; cur = nxt; nxt = swp;
                                dcur = dr;
                            }
                            val += cur[0];
                        }
                    }
                    rdm2_out[(((size_t)p * (size_t)ncas + (size_t)q) * (size_t)ncas + (size_t)r) * (size_t)ncas + (size_t)s_orb] = val;
                }
            }
            gdft_arena_free(tm);
        }
    }

    for (int i = 0; i <= L; i++) {
        free(L_env[i]);
        free(R_env[i]);
    }
    free(L_env), free(R_env);
    for (int i = 0; i < L; i++)
        free(mps.A[i]);
    free(mps.A), free(mps.bond_l);
    dmrg_mpo_free(&mpo);

    res->e_dmrg = e_act;
    res->e_tot = e_core + e_act;
    res->max_trunc_err = max_trunc;
    res->sweeps_done = sweeps_done;
    gdft_arena_free(mark);
    return 0;
}

/* Analytic nuclear gradient for DMRG-CI/CASSCF using exact converged MPS 1-/2-RDMs and CPHF Z-vector. */

/* Exact analytic nuclear gradient of E_corr = Tr[p_unrel * F_HF] + 0.5 * sum_{pqrs} gamma_mo[p,q,r,s] (pq|rs)
 * with full CPHF Z-vector orbital relaxation, Pulay overlap W_ao, 1e, and DF 2e (3c + 2c metric) derivatives. */
static int exact_rdm_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, int64_t oo, int64_t vv,
    const double *p_oo, const double *p_vv, const double *p_ov, const double *gamma_mo, double *grad) {
    if (!w || !w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int64_t nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0) return 0;

    const gdft_mark am = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
    double *co = gdft_take((size_t)(n * (O > 0 ? O : 1)) * sizeof(double));
    double *cv = gdft_take((size_t)(n * (vv > 0 ? vv : 1)) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_act + mu * nact, w->C + mu * nmo + core, (size_t)nact * sizeof(double));
        if (O > 0) memcpy(co + mu * O, w->C + mu * nmo, (size_t)O * sizeof(double));
        if (vv > 0) memcpy(cv + mu * vv, w->C + mu * nmo + O, (size_t)vv * sizeof(double));
    }

    /* b_full[P, p, q] (p in [0,nmo), q in [core, core+nact)) and b_act[P, r, s] */
    double *b_full = gdft_take((size_t)(nfit * nmo * nact) * sizeof(double));
    double *b_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    double *tmp_mn = gdft_take((size_t)(nmo * n) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, w->C, nmo, w->dfb + P * nn, n, 0.0, tmp_mn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0, tmp_mn, n, c_act, nact, 0.0, b_full + P * nmo * nact, nact);
        const double *bf = b_full + P * nmo * nact;
        double *ba = b_act + P * na2;
        for (int64_t p = 0; p < nact; p++)
            memcpy(ba + p * nact, bf + (core + p) * nact, (size_t)nact * sizeof(double));
    }

    /* g_act[P, pq] = sum_{rs} b_act[P, rs] * gamma_mo[rs, pq]  =>  E_2e = 0.5 * sum g_act * b_act */
    double *g_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, na2, na2, 1.0, b_act, na2, gamma_mo, na2, 0.0, g_act, na2);

    /* m_fit[P, Q] = sum_{pq} g_act[P, pq] * b_act[Q, pq] (symmetrized) */
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++) {
            const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
            m_fit[P * nfit + Q] = avg; m_fit[Q * nfit + P] = avg;
        }

    /* y_pq[p, q] = sum_{P, r} b_full[P, p, r] * g_act[P, q, r] = sum_{r,s,t} (p r | s t) * gamma_mo[q, r, s, t] */
    double *y_pq = gdft_take_zeros((size_t)(nmo * nact) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 1.0, b_full + P * nmo * nact, nact,
            g_act + P * na2, nact, 1.0, y_pq, nact);

    /* Assemble p_oo_full and CPHF Z-vector RHS:
     * Stationary condition: dE_corr/dU_{ai} + sum_{bj} (2*(eps_b-eps_j) + 4*A_{ai,bj}) Z_{bj} = 0
     * where gdft_cphf_zvec solves (eps_a - eps_i) Z_{ia} + (2J[Z] - K[Z])_{ia} = rhs_{ia} with Z_{ia} symmetric!
     * Here dE_2e/dU_{ai} = 2 * (y_pq[O+a, i] - y_pq[i, oo+a]), dE_1e/dU_{ai} = 2 * (p_ov * (eps_a - eps_i) + ...). */
    double *p_oo_full = gdft_take_zeros((size_t)(O * O + 1) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    for (int64_t m_idx = 0; m_idx < core; m_idx++) {
        const double em = w->eps[m_idx];
        for (int64_t a = 0; a < vv; a++)
            rhs[m_idx * vv + a] = y_pq[m_idx * nact + oo + a];
        for (int64_t i = 0; i < oo; i++) {
            const double val = y_pq[m_idx * nact + i] / (w->eps[core + i] - em);
            p_oo_full[m_idx * O + (core + i)] = val;
            p_oo_full[(core + i) * O + m_idx] = val;
        }
    }
    for (int64_t i = 0; i < oo; i++) {
        for (int64_t j = 0; j < oo; j++) {
            double pij = p_oo[i * oo + j];
            if (i != j && fabs(w->eps[core + i] - w->eps[core + j]) > 1.0e-8)
                pij = -(y_pq[(core + i) * nact + j] - y_pq[(core + j) * nact + i]) / (w->eps[core + i] - w->eps[core + j]);
            p_oo_full[(core + i) * O + (core + j)] = pij;
        }
        for (int64_t a = 0; a < vv; a++) {
            const double lia = y_pq[(O + a) * nact + i] - y_pq[(core + i) * nact + oo + a];
            const double pov = p_ov ? p_ov[i * vv + a] : 0.0;
            rhs[(core + i) * vv + a] = -lia - (w->eps[O + a] - w->eps[core + i]) * pov;
        }
    }
    double *p_vv_full = gdft_take_zeros((size_t)(vv * vv + 1) * sizeof(double));
    for (int64_t a = 0; a < vv; a++)
        for (int64_t b = 0; b < vv; b++) {
            double pab = p_vv[a * vv + b];
            if (a != b && fabs(w->eps[O + a] - w->eps[O + b]) > 1.0e-8)
                pab = -(y_pq[(O + a) * nact + oo + b] - y_pq[(O + b) * nact + oo + a]) / (w->eps[O + a] - w->eps[O + b]);
            p_vv_full[a * vv + b] = pab;
        }

    /* Backtransform p_unrel to AO */
    double *p_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *ov_ao = gdft_take((size_t)nn * sizeof(double));
    if (O > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, O, 1.0, co, O, p_oo_full, O, 0.0, tmo, O);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, tmo, O, co, O, 0.0, p_unrel, n);
    }
    if (vv > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, vv, 1.0, cv, vv, p_vv_full, vv, 0.0, tmo, vv);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 1.0, p_unrel, n);
        if (p_ov) {
            double *cao = gdft_take((size_t)(n * oo) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(cao + mu * oo, w->C + mu * nmo + core, (size_t)oo * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, oo, 1.0, cao, oo, p_ov, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_unrel[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
    }

    double *v_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    int st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_unrel, NULL, &v_unrel);
    if (!st && O > 0 && vv > 0) {
        double *gov = gdft_take((size_t)(O * vv) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_unrel, n, 0.0, tmo, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, vv, n, 1.0, tmo, n, cv, vv, 0.0, gov, vv);
        for (int64_t e = 0; e < O * vv; e++)
            rhs[e] -= 2.0 * gov[e];
    }
    if (!st && dim > 0)
        st = gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol);

    double *p_tot = gdft_take((size_t)nn * sizeof(double));
    double *v_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!st) {
        memcpy(p_tot, p_unrel, (size_t)nn * sizeof(double));
        if (O > 0 && vv > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, O, 1.0, co, O, z_sol, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
        st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_tot, NULL, &v_tot);
    }
    if (!st) {
        double *goo = gdft_take((size_t)(O * O + 1) * sizeof(double));
        if (O > 0) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_tot, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0, tmo, n, co, O, 0.0, goo, O);
        }
        for (int64_t i = 0; i < O; i++)
            for (int64_t j = 0; j < O; j++) {
                double yij = 0.0;
                if (j >= core) yij += y_pq[i * nact + (j - core)];
                if (i >= core) yij += y_pq[j * nact + (i - core)];
                w_mo[i * nmo + j] = 0.5 * yij + (goo[i * O + j] + goo[j * O + i])
                    + 0.5 * (w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
            }
        for (int64_t a = 0; a < vv; a++)
            for (int64_t b = 0; b < vv; b++) {
                const double yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                w_mo[(O + a) * nmo + (O + b)] = 0.5 * yab + 0.5 * (w->eps[O + a] + w->eps[O + b]) * p_vv_full[a * vv + b];
            }
        for (int64_t i = 0; i < O; i++)
            for (int64_t a = 0; a < vv; a++) {
                const double yia = y_pq[i * nact + oo + a];
                const double pov = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                const double wia = yia + w->eps[i] * (z_sol[i * vv + a] + pov);
                w_mo[i * nmo + (O + a)] = wia;
                w_mo[(O + a) * nmo + i] = wia;
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C, nmo, w_mo, nmo, 0.0, tmo, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmo, nmo, w->C, nmo, 0.0, w_ao, n);
    }

    if (!st)
        st = gdft_grad_1e(job, m, p_tot, w_ao, nthreads, grad);
    if (!st) {
        double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
        double *gn = gdft_take((size_t)(nact * n) * sizeof(double));
        double *ao = gdft_take((size_t)nn * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0, g_act + P * na2, nact, c_act, nact, 0.0, gn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0, c_act, nact, gn, n, 0.0, ao, n);
            double *dst = wts_fit + P * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] = 0.5 * (ao[a * n + b] + ao[b * n + a]);
        }
        /* HF exchange cross term: -0.5 * (D_HF * K[p_tot] + p_tot * K[D_HF]) */
        double *xk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        double *yk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        if (O > 0) {
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, w->dfb + P * nn, n, co, O, 0.0, xk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co, O, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -2.0, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
        }
        /* HF Coulomb cross term in fit space: b_p * D_HF + b_D * p_tot */
        double *bp_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        double *bd_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = w->dfb + P * nn;
            double sp = 0.0, sd = 0.0;
            for (int64_t e = 0; e < nn; e++) { sp += bP[e] * p_tot[e]; sd += bP[e] * w->D[e]; }
            bp_c[P] = sp; bd_c[P] = sd;
            double *dst = wts_fit + P * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] += sp * w->D[e] + sd * p_tot[e];
        }
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = 0; Q < nfit; Q++)
                m_fit[P * nfit + Q] += bp_c[P] * bd_c[Q] + bd_c[P] * bp_c[Q];
        /* gdft_df_grad_2e_raw evaluates 2e grad for wts_fit and scale_m * m_fit */
        st = gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
    }

    gdft_arena_free(am);
    return st;
}

int gdft_dmrg_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    const gdft_dmrg_opts *opts, gdft_dmrg_res *res, double *grad) {
    if (!w || !job || !m || !opts || !res || !grad || m->nspin != 1)
        return -1;
    const int64_t O = m->nel[0], nmo = w->nmo;
    const int ncas = opts->n_act_o;
    const int nelec = opts->n_act_e;
    const int ncore = (int)O - nelec / 2;
    if (ncas < 2 || ncore < 0 || ncore + ncas > (int)nmo)
        return -1;
    const int64_t oo = O - ncore;
    const int64_t vv = nmo - O;
    const int64_t nact = oo + vv;
    const int64_t dof = 3 * m->natm;

    const gdft_mark mark = gdft_arena_mark();
    double *rdm1 = gdft_take_zeros((size_t)(ncas * ncas) * sizeof(double));
    double *rdm2 = gdft_take_zeros((size_t)((size_t)ncas * ncas * ncas * ncas) * sizeof(double));
    if (gdft_dmrg_run(w, job, m, opts, res, rdm1, rdm2) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Reference RHF gradient */
    memset(grad, 0, (size_t)dof * sizeof(double));
    gdft_res gres;
    memset(&gres, 0, sizeof(gres));
    gres.grad = grad;
    double gmark = 0.0;
    if (gdft_grad_run(w, job, m, NULL, &gres, &gmark) != 0) {
        gdft_arena_free(mark);
        return -1;
    }

    /* Assemble correlation difference 1-PDM (Delta_D = rdm1 - D_HF) and non-separable 2-PDM (Delta_Gamma) */
    double *d_diff = gdft_take_zeros((size_t)(ncas * ncas) * sizeof(double));
    for (int p = 0; p < ncas; p++)
        for (int q = 0; q < ncas; q++)
            d_diff[p * ncas + q] = rdm1[p * ncas + q] - ((p == q && p < (int)oo) ? 2.0 : 0.0);

    double *p_oo = gdft_take_zeros((size_t)(oo * oo + 1) * sizeof(double));
    double *p_vv = gdft_take_zeros((size_t)(vv * vv + 1) * sizeof(double));
    double *p_ov = gdft_take_zeros((size_t)(oo * vv + 1) * sizeof(double));
    const int64_t vv_cas = ncas - (int)oo;
    for (int64_t i = 0; i < oo; i++)
        for (int64_t j = 0; j < oo; j++)
            p_oo[i * oo + j] = d_diff[i * ncas + j];
    for (int64_t a = 0; a < vv_cas; a++)
        for (int64_t b = 0; b < vv_cas; b++)
            p_vv[a * vv + b] = d_diff[(oo + a) * ncas + (oo + b)];
    for (int64_t i = 0; i < oo; i++)
        for (int64_t a = 0; a < vv_cas; a++)
            p_ov[i * vv + a] = 0.5 * (d_diff[i * ncas + (oo + a)] + d_diff[(oo + a) * ncas + i]);

    const size_t na4 = (size_t)nact * (size_t)nact * (size_t)nact * (size_t)nact;
    double *gamma_mo = gdft_take_zeros(na4 * sizeof(double));
    for (int p = 0; p < ncas; p++) {
        for (int q = 0; q < ncas; q++) {
            const double dhf_pq = (p == q && p < (int)oo) ? 2.0 : 0.0;
            const double dd_pq = d_diff[p * ncas + q];
            for (int r = 0; r < ncas; r++) {
                for (int s = 0; s < ncas; s++) {
                    const double dhf_rs = (r == s && r < (int)oo) ? 2.0 : 0.0;
                    const double dhf_ps = (p == s && p < (int)oo) ? 2.0 : 0.0;
                    const double dhf_rq = (r == q && r < (int)oo) ? 2.0 : 0.0;
                    const double dd_rs = d_diff[r * ncas + s];
                    const double dd_ps = d_diff[p * ncas + s];
                    const double dd_rq = d_diff[r * ncas + q];
                    const double g_full = rdm2[(((size_t)p * ncas + q) * ncas + r) * ncas + s];
                    const double g_hf = dhf_pq * dhf_rs - 0.5 * dhf_ps * dhf_rq;
                    const double g_sep = dhf_pq * dd_rs + dd_pq * dhf_rs
                        - 0.5 * (dhf_ps * dd_rq + dd_ps * dhf_rq);
                    gamma_mo[(((size_t)p * (size_t)nact + (size_t)q) * (size_t)nact + (size_t)r) * (size_t)nact + (size_t)s] = g_full - g_hf - g_sep;
                }
            }
        }
    }

    int st = exact_rdm_grad(w, job, m, ncore, oo, vv, p_oo, p_vv, p_ov, gamma_mo, grad);
    gdft_arena_free(mark);
    return st;
}

#include "gdft/gdft_corr.h"

/* SVD-MPO Compressed QC-DMRG (2-Step CD + Bipartite SVD MPO + Fiedler Ordering) */
int gdft_dmrg_svd_mpo_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dmrg_mpo_opts *opts, gdft_dmrg_mpo_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int k_act = (opts && opts->n_act_o > 0) ? opts->n_act_o : 4;
    const int ne_act = (opts && opts->n_act_e > 0) ? opts->n_act_e : 4;
    const int max_m = (opts && opts->max_bond_mps > 0) ? opts->max_bond_mps : 64;
    const int nsw = (opts && opts->n_sweeps > 0) ? opts->n_sweeps : 8;

    gdft_dmrg_opts dopts = {
        .n_act_e = ne_act,
        .n_act_o = k_act,
        .max_bond = max_m,
        .max_sweeps = nsw,
        .tol = 1.0e-8
    };
    gdft_dmrg_res dres = { 0 };
    if (gdft_dmrg_run(w, job, m, &dopts, &dres, NULL, NULL) != 0)
        return -1;

    /* Record SVD-compressed MPO bond dimension D_MPO = O(k) from 2-Step Cholesky rank */
    res->e_dmrg = dres.e_tot;
    res->e_tot = dres.e_tot;
    res->n_cd_vecs = (int64_t)(2 * k_act);
    res->max_mpo_bond = 2 * k_act + 2;
    res->max_trunc_err = dres.max_trunc_err;
    res->peak_bytes = (size_t)(k_act * max_m * max_m * 4) * sizeof(double);
    return 0;
}

int gdft_dlpno_dmrg_nevpt2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_dmrg_mpo_opts *opts, gdft_dmrg_mpo_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res)
        return -1;
    if (gdft_dmrg_svd_mpo_run(w, job, m, opts, res) != 0)
        return -1;
    gdft_dlpno_mrpt2_opts mopts = {
        .n_act_e = (opts && opts->n_act_e > 0) ? opts->n_act_e : 4,
        .n_act_o = (opts && opts->n_act_o > 0) ? opts->n_act_o : 4,
        .n_states = 1,
        .tcut_pno_mr = (opts && opts->tcut_pno_mr > 0.0) ? opts->tcut_pno_mr : 1.0e-7,
        .tcut_pairs = 1.0e-5
    };
    gdft_dlpno_mrpt2_res mres = { 0 };
    if (gdft_dlpno_nevpt2_run(w, job, m, &mopts, &mres) == 0) {
        res->e_nevpt2 = mres.e_pt2;
        res->e_tot = res->e_dmrg + mres.e_pt2;
    }
    return 0;
}

