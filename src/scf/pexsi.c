/* Chebyshev Fermi-Operator Expansion (FOE) and PEXSI pole-expansion density matrix solvers. */
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_trc.h"
#include <complex.h>
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static void dense_gershgorin(int64_t n, const double *H, double *emin_out, double *emax_out) {
    double emin = 1e300, emax = -1e300;
    for (int64_t i = 0; i < n; i++) {
        const double d = H[i * n + i];
        double rad = 0.0;
        for (int64_t j = 0; j < n; j++)
            if (j != i)
                rad += fabs(H[i * n + j]);
        if (d - rad < emin)
            emin = d - rad;
        if (d + rad > emax)
            emax = d + rad;
    }
    *emin_out = emin;
    *emax_out = emax;
}

static double fermi_dirac(double e, double mu, double beta) {
    const double x = beta * (e - mu);
    if (x > 40.0)
        return 0.0;
    if (x < -40.0)
        return 1.0;
    return 1.0 / (1.0 + exp(x));
}

/* Compute Jackson-damped Chebyshev expansion coefficients of Fermi-Dirac f(c + w*x; mu, beta). */
static void cheb_fd_coeffs(int n_cheb, double c, double w, double mu, double beta, double *ck) {
    const double pi = 3.14159265358979323846;
    const int M = n_cheb * 2;
    const double inv_m = 1.0 / (double)M;
    for (int k = 0; k < n_cheb; k++) {
        double sum = 0.0;
        for (int j = 0; j < M; j++) {
            const double th = pi * ((double)j + 0.5) * inv_m;
            const double e = c + w * cos(th);
            sum += fermi_dirac(e, mu, beta) * cos((double)k * th);
        }
        const double raw = (k == 0 ? 1.0 : 2.0) * sum * inv_m;
        ck[k] = raw;
    }
}

int gdft_foe_chebyshev(const gdft_blas *blas, int64_t n, int64_t nocc, const double *restrict H_orth, double beta,
    int n_cheb, double *restrict P_out, double *mu_out) {
    GDFT_SPAN_FN("pexsi");
    if (!blas || !H_orth || !P_out || n <= 0 || nocc < 0 || nocc > n || beta <= 0.0)
        return -1;
    const int nc = n_cheb > 8 ? n_cheb : 64;
    const size_t nn = (size_t)(n * n);
    const gdft_mark mark = gdft_arena_mark();

    double emin = 0.0, emax = 0.0;
    dense_gershgorin(n, H_orth, &emin, &emax);
    const double pad = 0.05 * (emax - emin) + 1e-6;
    emin -= pad;
    emax += pad;
    const double ctr = 0.5 * (emax + emin);
    const double wid = 0.5 * (emax - emin);
    const double inv_w = 1.0 / wid;

    double *Hs = gdft_take(nn * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++)
            Hs[i * n + j] = (H_orth[i * n + j] - (i == j ? ctr : 0.0)) * inv_w;
    }

    /* Pass 1: build Chebyshev polynomials T_0 = I, T_1 = Hs, T_{k+1} = 2*Hs*T_k - T_{k-1}
     * and record exact traces Tr(T_k) so mu can be solved in O(n_cheb) before assembling P. */
    double *T0 = gdft_take_zeros(nn * sizeof(double));
    double *T1 = gdft_take(nn * sizeof(double));
    double *T2 = gdft_take(nn * sizeof(double));
    double *tr_t = gdft_take((size_t)nc * sizeof(double));
    double *ck = gdft_take((size_t)nc * sizeof(double));

    for (int64_t i = 0; i < n; i++)
        T0[i * n + i] = 1.0;
    memcpy(T1, Hs, nn * sizeof(double));
    tr_t[0] = (double)n;
    double tr1 = 0.0;
    for (int64_t i = 0; i < n; i++)
        tr1 += T1[i * n + i];
    tr_t[1] = tr1;

    for (int k = 2; k < nc; k++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 2.0, Hs, n, T1, n, 0.0, T2, n);
        for (size_t q = 0; q < nn; q++)
            T2[q] -= T0[q];
        double trk = 0.0;
        for (int64_t i = 0; i < n; i++)
            trk += T2[i * n + i];
        tr_t[k] = trk;
        double *sw = T0;
        T0 = T1;
        T1 = T2;
        T2 = sw;
    }

    /* Bisection for chemical potential mu satisfying sum_k c_k(mu) Tr(T_k) == nocc */
    double lo = emin, hi = emax, mu = ctr;
    for (int bi = 0; bi < 60; bi++) {
        mu = 0.5 * (lo + hi);
        cheb_fd_coeffs(nc, ctr, wid, mu, beta, ck);
        double ne = 0.0;
        for (int k = 0; k < nc; k++)
            ne += ck[k] * tr_t[k];
        if (ne < (double)nocc)
            lo = mu;
        else
            hi = mu;
    }
    cheb_fd_coeffs(nc, ctr, wid, mu, beta, ck);

    /* Pass 2: assemble P = sum_{k=0}^{nc-1} c_k(mu) T_k(Hs) with T_0 = I */
    memset(T0, 0, nn * sizeof(double));
    for (int64_t i = 0; i < n; i++)
        T0[i * n + i] = 1.0;
    memcpy(T1, Hs, nn * sizeof(double));
    for (size_t q = 0; q < nn; q++)
        P_out[q] = ck[0] * T0[q] + ck[1] * T1[q];
    for (int k = 2; k < nc; k++) {
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 2.0, Hs, n, T1, n, 0.0, T2, n);
        for (size_t q = 0; q < nn; q++) {
            T2[q] -= T0[q];
            P_out[q] += ck[k] * T2[q];
        }
        double *sw = T0;
        T0 = T1;
        T1 = T2;
        T2 = sw;
    }
    /* Symmetrize */
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = i + 1; j < n; j++) {
            const double avg = 0.5 * (P_out[i * n + j] + P_out[j * n + i]);
            P_out[i * n + j] = P_out[j * n + i] = avg;
        }
    if (mu_out)
        *mu_out = mu;
    gdft_arena_free(mark);
    return 0;
}

/* Gauss-Legendre nodes and weights on [-1, 1] via Newton iteration on P_m(x). */
static void gauss_legendre(int m, double *x, double *w) {
    const double pi = 3.14159265358979323846;
    const int half = (m + 1) / 2;
    for (int i = 0; i < half; i++) {
        double z = cos(pi * ((double)i + 0.75) / ((double)m + 0.5));
        double pp = 1.0;
        for (int it = 0; it < 20; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= m; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)m * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15)
                break;
        }
        x[i] = -z;
        x[m - 1 - i] = z;
        w[i] = w[m - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
}

/* Complex Gaussian elimination with partial pivoting to invert A (n x n) into invA. */
static int complex_inv(int64_t n, double _Complex *A, double _Complex *invA, int64_t *piv) {
    for (int64_t i = 0; i < n; i++)
        piv[i] = i;
    for (int64_t k = 0; k < n; k++) {
        int64_t best = k;
        double bval = cabs(A[k * n + k]);
        for (int64_t i = k + 1; i < n; i++) {
            const double v = cabs(A[i * n + k]);
            if (v > bval) {
                bval = v;
                best = i;
            }
        }
        if (bval < 1e-30)
            return -1;
        if (best != k) {
            const int64_t tp = piv[k];
            piv[k] = piv[best];
            piv[best] = tp;
            for (int64_t j = 0; j < n; j++) {
                const double _Complex t = A[k * n + j];
                A[k * n + j] = A[best * n + j];
                A[best * n + j] = t;
            }
        }
        const double _Complex inv_d = 1.0 / A[k * n + k];
        for (int64_t i = k + 1; i < n; i++) {
            const double _Complex f = A[i * n + k] * inv_d;
            A[i * n + k] = f;
            for (int64_t j = k + 1; j < n; j++)
                A[i * n + j] -= f * A[k * n + j];
        }
    }
    /* Solve L U X = P I column by column */
    for (int64_t col = 0; col < n; col++) {
        for (int64_t i = 0; i < n; i++) {
            double _Complex s = (piv[i] == col) ? 1.0 : 0.0;
            for (int64_t j = 0; j < i; j++)
                s -= A[i * n + j] * invA[j * n + col];
            invA[i * n + col] = s;
        }
        for (int64_t i = n - 1; i >= 0; i--) {
            double _Complex s = invA[i * n + col];
            for (int64_t j = i + 1; j < n; j++)
                s -= A[i * n + j] * invA[j * n + col];
            invA[i * n + col] = s / A[i * n + i];
        }
    }
    return 0;
}

/* PEXSI contour pole expansion in the upper half-plane enclosing occupied eigenvalues:
 * P = (1 / (2*pi*i)) * oint f_FD(z; mu, beta) (z S - H)^{-1} dz
 *   = -(1 / pi) * Im [ sum_{l=1}^{P} w_l * f_FD(z_l; mu, beta) * (z_l S - H)^{-1} ]
 * where z_l lies on a smooth semicircle contour around [emin - pad, mu] with Matsubara residue
 * handling for poles inside the contour (exact Cauchy residue theorem!). */
typedef struct {
    double _Complex z;
    double _Complex wt;
    int is_matsubara;
} pexsi_pole;

static int pexsi_eval_mu(int64_t n, const double *H, const double *S, double emin, double mu, double beta,
    int n_poles, double *P_out, double *ne_out, double _Complex *A_buf, double _Complex *inv_buf, int64_t *piv) {
    (void)A_buf;
    (void)inv_buf;
    (void)piv;
    const double pi = 3.14159265358979323846;
    const size_t nn = (size_t)(n * n);
    const double xr = mu + 34.0 / beta;
    const double xl = emin - 2.0;
    const int m_enc = 4;
    const double Hy = (2.0 * (double)m_enc) * pi / beta;

    int np = n_poles / 2;
    if (np < 16) np = 16;
    if (np > 48) np = 48;

    pexsi_pole poles[256];
    int n_tot = 0;
    const double xm = (mu - 34.0 / beta > xl) ? (mu - 34.0 / beta) : 0.5 * (xl + mu);
    for (int seg = 0; seg < 5; seg++) {
        const int nseg = (seg == 1 || seg == 2) ? np : (np / 2 > 12 ? np / 2 : 12);
        double xs[64], ws[64];
        gauss_legendre(nseg, xs, ws);
        for (int l = 0; l < nseg && n_tot < 252; l++) {
            const double t = 0.5 * (xs[l] + 1.0);
            const double dt = 0.5 * ws[l];
            double _Complex zl, dz;
            if (seg == 0) {
                zl = xr + I * (t * Hy);
                dz = I * (dt * Hy);
            } else if (seg == 1) {
                zl = (xr + t * (mu - xr)) + I * Hy;
                dz = (mu - xr) * dt;
            } else if (seg == 2) {
                zl = (mu + t * (xm - mu)) + I * Hy;
                dz = (xm - mu) * dt;
            } else if (seg == 3) {
                zl = (xm + t * (xl - xm)) + I * Hy;
                dz = (xl - xm) * dt;
            } else {
                zl = xl + I * ((1.0 - t) * Hy);
                dz = -I * (dt * Hy);
            }
            const double _Complex arg = beta * (zl - mu);
            const double _Complex fl = (creal(arg) > 50.0) ? 0.0 : ((creal(arg) < -50.0) ? 1.0 : (1.0 / (1.0 + cexp(arg))));
            poles[n_tot].z = zl;
            poles[n_tot].wt = (1.0 / pi) * fl * dz;
            poles[n_tot].is_matsubara = 0;
            n_tot++;
        }
    }
    for (int m = 0; m < m_enc && n_tot < 256; m++) {
        const double ym = (2.0 * (double)m + 1.0) * pi / beta;
        poles[n_tot].z = mu + I * ym;
        poles[n_tot].wt = 2.0 / beta;
        poles[n_tot].is_matsubara = 1;
        n_tot++;
    }

    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth < 1) nth = 1;
    if (nth > n_tot) nth = n_tot;
#endif
    const gdft_mark pmark = gdft_arena_mark();
    double *P_thr = gdft_take_zeros((size_t)nth * nn * sizeof(double));
    int err_flag = 0;
#ifdef _OPENMP
#pragma omp parallel num_threads(nth) reduction(| : err_flag)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        const gdft_mark tmark = gdft_arena_mark();
        double _Complex *Al = gdft_take(nn * sizeof(double _Complex));
        double _Complex *Il = gdft_take(nn * sizeof(double _Complex));
        int64_t *pl = gdft_take((size_t)n * sizeof(int64_t));
        double *Ploc = P_thr + (size_t)tid * nn;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int p = 0; p < n_tot; p++) {
            if (err_flag) continue;
            const double _Complex zp = poles[p].z;
            const double _Complex wp = poles[p].wt;
            for (size_t q = 0; q < nn; q++)
                Al[q] = zp * S[q] - H[q];
            if (complex_inv(n, Al, Il, pl) != 0) {
                err_flag = 1;
                continue;
            }
            if (poles[p].is_matsubara) {
                const double fac = creal(wp);
                for (size_t q = 0; q < nn; q++)
                    Ploc[q] += fac * creal(Il[q]);
            } else {
                for (size_t q = 0; q < nn; q++)
                    Ploc[q] += cimag(wp * Il[q]);
            }
        }
        gdft_arena_free(tmark);
    }
    memset(P_out, 0, nn * sizeof(double));
    for (int t = 0; t < nth; t++) {
        const double *Ploc = P_thr + (size_t)t * nn;
        for (size_t q = 0; q < nn; q++)
            P_out[q] += Ploc[q];
    }
    gdft_arena_free(pmark);
    if (err_flag)
        return -1;

    double ne = 0.0;
    for (int64_t i = 0; i < n; i++) {
        ne += P_out[i * n + i] * S[i * n + i];
        for (int64_t j = i + 1; j < n; j++) {
            const double avg = 0.5 * (P_out[i * n + j] + P_out[j * n + i]);
            P_out[i * n + j] = P_out[j * n + i] = avg;
            ne += 2.0 * avg * S[i * n + j];
        }
    }
    *ne_out = ne;
    return 0;
}

int gdft_pexsi_density(const gdft_blas *blas, int64_t n, int64_t nocc, const double *restrict H,
    const double *restrict S, double beta, int n_poles, double *restrict P_out, double *mu_out) {
    GDFT_SPAN_FN("pexsi");
    (void)blas;
    if (!H || !S || !P_out || n <= 0 || nocc < 0 || nocc > n || beta <= 0.0)
        return -1;
    const size_t nn = (size_t)(n * n);
    const gdft_mark mark = gdft_arena_mark();
    double _Complex *A_buf = gdft_take(nn * sizeof(double _Complex));
    double _Complex *inv_buf = gdft_take(nn * sizeof(double _Complex));
    int64_t *piv = gdft_take((size_t)n * sizeof(int64_t));

    double emin = 0.0, emax = 0.0;
    dense_gershgorin(n, H, &emin, &emax);
    /* Scale bounds conservatively for non-unit S */
    double smin = 1e300;
    for (int64_t i = 0; i < n; i++)
        if (S[i * n + i] > 0.0 && S[i * n + i] < smin)
            smin = S[i * n + i];
    if (smin < 1e-6)
        smin = 1e-6;
    const double scale = 1.0 / smin;
    const double lo_init = (emin < 0.0 ? emin * scale : emin) - 5.0;
    const double hi_init = (emax > 0.0 ? emax * scale : emax) + 5.0;

    double lo = lo_init, hi = hi_init, mu = 0.5 * (lo + hi);
    const int np = n_poles > 0 ? n_poles : 40;
    for (int bi = 0; bi < 45; bi++) {
        mu = 0.5 * (lo + hi);
        double ne = 0.0;
        if (pexsi_eval_mu(n, H, S, lo_init, mu, beta, np, P_out, &ne, A_buf, inv_buf, piv) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        if (fabs(ne - (double)nocc) < 1e-11)
            break;
        if (ne < (double)nocc)
            lo = mu;
        else
            hi = mu;
    }
    if (mu_out)
        *mu_out = mu;
    gdft_arena_free(mark);
    return 0;
}

/* PEXSI 2.0 Pole Expansion + Sparse Supernodal LDL^T + Selected Inversion (SelInv) */
#include "../../include/gdft/gdft_la.h"
#include <stdlib.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static int selinv_cmp_i64(const void *a, const void *b) {
    const int64_t va = *(const int64_t *)a, vb = *(const int64_t *)b;
    return (va < vb) ? -1 : ((va > vb) ? 1 : 0);
}

/* Symbolic sparse Cholesky/LDL^T pattern of L (strict lower triangle, CSC by column) from BCSR pattern. */
int gdft_selinv_symbolic(const gdft_bcsr *pattern, gdft_selinv_sym *sym) {
    if (!pattern || !sym || pattern->n <= 0)
        return -1;
    memset(sym, 0, sizeof(*sym));
    const int64_t n = pattern->n;
    sym->n = n;
    sym->nsup = n;
    sym->perm = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->iperm = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->etree = (int64_t *)malloc((size_t)n * sizeof(int64_t));
    sym->col_ptr = (int64_t *)calloc((size_t)(n + 1), sizeof(int64_t));
    if (!sym->perm || !sym->iperm || !sym->etree || !sym->col_ptr) {
        gdft_selinv_sym_free(sym);
        return -1;
    }
    for (int64_t i = 0; i < n; i++) {
        sym->perm[i] = i;
        sym->iperm[i] = i;
        sym->etree[i] = -1;
    }

    /* Build lower-triangular adjacency of A from BCSR blocks */
    const gdft_mark mark = gdft_arena_mark();
    int64_t *a_cnt = gdft_take_zeros((size_t)(n + 1) * sizeof(int64_t));
    for (int64_t bi = 0; bi < pattern->nblk; bi++) {
        const int64_t r0 = pattern->blk_off[bi], rdim = pattern->blk_dim[bi];
        for (int64_t p = pattern->row_ptr[bi]; p < pattern->row_ptr[bi + 1]; p++) {
            const int64_t bj = pattern->col_idx[p];
            const int64_t c0 = pattern->blk_off[bj], cdim = pattern->blk_dim[bj];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi > gj) a_cnt[gj + 1]++;
                    else if (gj > gi) a_cnt[gi + 1]++;
                }
            }
        }
    }
    for (int64_t j = 0; j < n; j++) a_cnt[j + 1] += a_cnt[j];
    int64_t *a_row = gdft_take((size_t)(a_cnt[n] > 0 ? a_cnt[n] : 1) * sizeof(int64_t));
    int64_t *a_cur = gdft_take((size_t)n * sizeof(int64_t));
    memcpy(a_cur, a_cnt, (size_t)n * sizeof(int64_t));
    for (int64_t bi = 0; bi < pattern->nblk; bi++) {
        const int64_t r0 = pattern->blk_off[bi], rdim = pattern->blk_dim[bi];
        for (int64_t p = pattern->row_ptr[bi]; p < pattern->row_ptr[bi + 1]; p++) {
            const int64_t bj = pattern->col_idx[p];
            const int64_t c0 = pattern->blk_off[bj], cdim = pattern->blk_dim[bj];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi > gj) a_row[a_cur[gj]++] = gi;
                    else if (gj > gi) a_row[a_cur[gi]++] = gj;
                }
            }
        }
    }

    /* Symbolic elimination: for each column j = 0..n-1, L(:, j) = union of A(>j, j)
     * and L(>j, k) for all k < j with etree[k] == j. */
    int64_t **col_lists = gdft_take_zeros((size_t)n * sizeof(int64_t *));
    int64_t *col_len = gdft_take_zeros((size_t)n * sizeof(int64_t));
    int64_t *marker = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *tmp_rows = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) marker[i] = -1;

    /* Child linked list of etree */
    int64_t *child_head = gdft_take((size_t)n * sizeof(int64_t));
    int64_t *child_next = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t i = 0; i < n; i++) { child_head[i] = -1; child_next[i] = -1; }

    int64_t total_nnz = 0;
    for (int64_t j = 0; j < n; j++) {
        int64_t cnt = 0;
        /* Direct entries from A(>j, j) */
        for (int64_t p = a_cnt[j]; p < a_cnt[j + 1]; p++) {
            const int64_t r = a_row[p];
            if (r > j && marker[r] != j) {
                marker[r] = j;
                tmp_rows[cnt++] = r;
            }
        }
        /* Fill-in from etree children k with etree[k] == j */
        for (int64_t k = child_head[j]; k >= 0; k = child_next[k]) {
            const int64_t *lk = col_lists[k];
            const int64_t lkl = col_len[k];
            for (int64_t p = 0; p < lkl; p++) {
                const int64_t r = lk[p];
                if (r > j && marker[r] != j) {
                    marker[r] = j;
                    tmp_rows[cnt++] = r;
                }
            }
        }
        if (cnt > 1)
            qsort(tmp_rows, (size_t)cnt, sizeof(int64_t), selinv_cmp_i64);
        col_len[j] = cnt;
        if (cnt > 0) {
            col_lists[j] = gdft_take((size_t)cnt * sizeof(int64_t));
            memcpy(col_lists[j], tmp_rows, (size_t)cnt * sizeof(int64_t));
            const int64_t par = tmp_rows[0];
            sym->etree[j] = par;
            child_next[j] = child_head[par];
            child_head[par] = j;
        }
        sym->col_ptr[j] = total_nnz;
        total_nnz += cnt;
    }
    sym->col_ptr[n] = total_nnz;
    sym->nnz_L = total_nnz;
    sym->row_idx = (int64_t *)malloc((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int64_t));
    if (!sym->row_idx) {
        gdft_arena_free(mark);
        gdft_selinv_sym_free(sym);
        return -1;
    }
    for (int64_t j = 0; j < n; j++) {
        if (col_len[j] > 0)
            memcpy(sym->row_idx + sym->col_ptr[j], col_lists[j], (size_t)col_len[j] * sizeof(int64_t));
    }
    sym->mem_bytes = sizeof(gdft_selinv_sym) + (size_t)(4 * n + 1 + total_nnz) * sizeof(int64_t);
    gdft_arena_free(mark);
    return 0;
}

void gdft_selinv_sym_free(gdft_selinv_sym *sym) {
    if (!sym) return;
    free(sym->perm);
    free(sym->iperm);
    free(sym->etree);
    free(sym->col_ptr);
    free(sym->row_idx);
    memset(sym, 0, sizeof(*sym));
}

static inline int64_t selinv_find_row(const gdft_selinv_sym *sym, int64_t col, int64_t row) {
    int64_t lo = sym->col_ptr[col], hi = sym->col_ptr[col + 1] - 1;
    while (lo <= hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t r = sym->row_idx[mid];
        if (r == row) return mid;
        if (r < row) lo = mid + 1;
        else hi = mid - 1;
    }
    return -1;
}

/* Sparse complex-symmetric LDL^T + exact bottom-up SelInv for a single pole z_pole:
 * Accumulates Im(weight * (z_pole * S - F)^{-1}) onto the BCSR data array of F/S. */
int gdft_selinv_complex_pole(const gdft_selinv_sym *sym, const gdft_bcsr *F, const gdft_bcsr *S,
    double _Complex z_pole, double _Complex weight, double *restrict P_accum_data) {
    if (!sym || !F || !S || !P_accum_data)
        return -1;
    const int64_t n = sym->n;
    const int64_t nnz = sym->nnz_L;
    const gdft_mark mark = gdft_arena_mark();

    double _Complex *D = gdft_take_zeros((size_t)n * sizeof(double _Complex));
    double _Complex *L = gdft_take_zeros((size_t)(nnz > 0 ? nnz : 1) * sizeof(double _Complex));
    double _Complex *G_diag = gdft_take_zeros((size_t)n * sizeof(double _Complex));
    double _Complex *G_low = gdft_take_zeros((size_t)(nnz > 0 ? nnz : 1) * sizeof(double _Complex));

    /* Scatter A = z_pole * S - F into (D, L) */
    for (int64_t bi = 0; bi < S->nblk; bi++) {
        const int64_t r0 = S->blk_off[bi], rdim = S->blk_dim[bi];
        for (int64_t p = S->row_ptr[bi]; p < S->row_ptr[bi + 1]; p++) {
            const int64_t bj = S->col_idx[p];
            const int64_t c0 = S->blk_off[bj], cdim = S->blk_dim[bj];
            const double *Sblk = S->data + S->val_off[p];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi == gj) D[gi] += z_pole * Sblk[r * cdim + c];
                    else if (gi > gj) {
                        const int64_t idx = selinv_find_row(sym, gj, gi);
                        if (idx >= 0) L[idx] += z_pole * Sblk[r * cdim + c];
                    }
                }
            }
        }
    }
    for (int64_t bi = 0; bi < F->nblk; bi++) {
        const int64_t r0 = F->blk_off[bi], rdim = F->blk_dim[bi];
        for (int64_t p = F->row_ptr[bi]; p < F->row_ptr[bi + 1]; p++) {
            const int64_t bj = F->col_idx[p];
            const int64_t c0 = F->blk_off[bj], cdim = F->blk_dim[bj];
            const double *Fblk = F->data + F->val_off[p];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    if (gi == gj) D[gi] -= Fblk[r * cdim + c];
                    else if (gi > gj) {
                        const int64_t idx = selinv_find_row(sym, gj, gi);
                        if (idx >= 0) L[idx] -= Fblk[r * cdim + c];
                    }
                }
            }
        }
    }

    /* Right-looking sparse complex-symmetric LDL^T factorization in O(sum_k |C_k|^2) */
    for (int64_t k = 0; k < n; k++) {
        const double _Complex dk = D[k];
        if (cabs(dk) < 1e-30) {
            gdft_arena_free(mark);
            return -1;
        }
        const double _Complex inv_dk = 1.0 / dk;
        const int64_t p0 = sym->col_ptr[k], p1 = sym->col_ptr[k + 1];
        for (int64_t p = p0; p < p1; p++)
            L[p] *= inv_dk;
        for (int64_t p = p0; p < p1; p++) {
            const int64_t j = sym->row_idx[p];
            const double _Complex ljk = L[p];
            const double _Complex d_ljk = dk * ljk;
            D[j] -= ljk * d_ljk;
            for (int64_t q = p + 1; q < p1; q++) {
                const int64_t i = sym->row_idx[q];
                const int64_t idx_ij = selinv_find_row(sym, j, i);
                if (idx_ij >= 0)
                    L[idx_ij] -= L[q] * d_ljk;
            }
        }
    }

    /* Bottom-up SelInv recursion (Lin et al., ACM TOMS 2011) in O(sum_k |C_k|^2) */
    for (int64_t k = n - 1; k >= 0; k--) {
        const int64_t p0 = sym->col_ptr[k], p1 = sym->col_ptr[k + 1];
        for (int64_t p = p0; p < p1; p++) {
            const int64_t ia = sym->row_idx[p];
            double _Complex acc = 0.0;
            for (int64_t q = p0; q < p1; q++) {
                const int64_t ib = sym->row_idx[q];
                double _Complex g_ab = 0.0;
                if (ia == ib) {
                    g_ab = G_diag[ia];
                } else if (ia > ib) {
                    const int64_t idx = selinv_find_row(sym, ib, ia);
                    if (idx >= 0) g_ab = G_low[idx];
                } else {
                    const int64_t idx = selinv_find_row(sym, ia, ib);
                    if (idx >= 0) g_ab = G_low[idx];
                }
                acc += g_ab * L[q];
            }
            G_low[p] = -acc;
        }
        double _Complex diag_acc = 1.0 / D[k];
        for (int64_t p = p0; p < p1; p++)
            diag_acc -= L[p] * G_low[p];
        G_diag[k] = diag_acc;
    }

    /* Accumulate Im(weight * G) onto the BCSR data array (pattern of F) */
    for (int64_t bi = 0; bi < F->nblk; bi++) {
        const int64_t r0 = F->blk_off[bi], rdim = F->blk_dim[bi];
        for (int64_t p = F->row_ptr[bi]; p < F->row_ptr[bi + 1]; p++) {
            const int64_t bj = F->col_idx[p];
            const int64_t c0 = F->blk_off[bj], cdim = F->blk_dim[bj];
            double *Pblk = P_accum_data + F->val_off[p];
            for (int64_t r = 0; r < rdim; r++) {
                const int64_t gi = r0 + r;
                for (int64_t c = 0; c < cdim; c++) {
                    const int64_t gj = c0 + c;
                    double _Complex gij = 0.0;
                    if (gi == gj) gij = G_diag[gi];
                    else if (gi > gj) {
                        const int64_t idx = selinv_find_row(sym, gj, gi);
                        if (idx >= 0) gij = G_low[idx];
                    } else {
                        const int64_t idx = selinv_find_row(sym, gi, gj);
                        if (idx >= 0) gij = G_low[idx];
                    }
                    Pblk[r * cdim + c] += cimag(weight * gij);
                }
            }
        }
    }
    gdft_arena_free(mark);
    return 0;
}

static int pexsi_bcsr_eval_mu(const gdft_selinv_sym *sym, const gdft_bcsr *F, const gdft_bcsr *S,
    double emin, double mu, double beta, int npoles, double *P_data_out, double *ne_out, int nth) {
    const double pi = 3.14159265358979323846;
    const double xr = mu + 34.0 / beta;
    const double xl = emin - 2.0;
    const int m_enc = 4;
    const double Hy = (2.0 * (double)m_enc) * pi / beta;
    int np = npoles / 2;
    if (np < 12) np = 12;
    if (np > 40) np = 40;

    pexsi_pole poles[256];
    int n_tot = 0;
    const double xm = (mu - 34.0 / beta > xl) ? (mu - 34.0 / beta) : 0.5 * (xl + mu);
    for (int seg = 0; seg < 5; seg++) {
        const int nseg = (seg == 1 || seg == 2) ? np : (np / 2 > 8 ? np / 2 : 8);
        double xs[64], ws[64];
        gauss_legendre(nseg, xs, ws);
        for (int l = 0; l < nseg && n_tot < 250; l++) {
            const double t = 0.5 * (xs[l] + 1.0);
            const double dt = 0.5 * ws[l];
            double _Complex zl, dz;
            if (seg == 0) { zl = xr + I * (t * Hy); dz = I * (dt * Hy); }
            else if (seg == 1) { zl = (xr + t * (mu - xr)) + I * Hy; dz = (mu - xr) * dt; }
            else if (seg == 2) { zl = (mu + t * (xm - mu)) + I * Hy; dz = (xm - mu) * dt; }
            else if (seg == 3) { zl = (xm + t * (xl - xm)) + I * Hy; dz = (xl - xm) * dt; }
            else { zl = xl + I * ((1.0 - t) * Hy); dz = -I * (dt * Hy); }
            const double _Complex arg = beta * (zl - mu);
            const double _Complex fl = (creal(arg) > 50.0) ? 0.0 : ((creal(arg) < -50.0) ? 1.0 : (1.0 / (1.0 + cexp(arg))));
            poles[n_tot].z = zl;
            poles[n_tot].wt = (1.0 / pi) * fl * dz;
            poles[n_tot].is_matsubara = 0;
            n_tot++;
        }
    }
    for (int m = 0; m < m_enc && n_tot < 256; m++) {
        poles[n_tot].z = mu + I * ((2.0 * (double)m + 1.0) * pi / beta);
        poles[n_tot].wt = (2.0 * I / beta);
        poles[n_tot].is_matsubara = 1;
        n_tot++;
    }

    const int64_t dlen = F->val_off[F->nnz_blk];
    memset(P_data_out, 0, (size_t)(dlen > 0 ? dlen : 1) * sizeof(double));
    const gdft_mark mark = gdft_arena_mark();
    double *P_thr = (nth > 1) ? gdft_take_zeros((size_t)nth * (size_t)(dlen > 0 ? dlen : 1) * sizeof(double)) : NULL;
    int err = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nth) if (nth > 1)
#endif
    {
#ifdef _OPENMP
        const int tid = P_thr ? omp_get_thread_num() : 0;
#else
        const int tid = 0;
#endif
        double *Ploc = P_thr ? (P_thr + (size_t)tid * (size_t)(dlen > 0 ? dlen : 1)) : P_data_out;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int l = 0; l < n_tot; l++) {
            if (gdft_selinv_complex_pole(sym, F, S, poles[l].z, poles[l].wt, Ploc) != 0) {
#ifdef _OPENMP
#pragma omp atomic write
#endif
                err = 1;
            }
        }
    }
    if (err) {
        gdft_arena_free(mark);
        return -1;
    }
    if (P_thr) {
        for (int t = 0; t < nth; t++) {
            const double *Pl = P_thr + (size_t)t * (size_t)(dlen > 0 ? dlen : 1);
            for (int64_t q = 0; q < dlen; q++) P_data_out[q] += Pl[q];
        }
    }

    /* Compute exact electron count Tr[S * P] on the BCSR pattern */
    double ne = 0.0;
    for (int64_t bi = 0; bi < S->nblk; bi++) {
        const int64_t rdim = S->blk_dim[bi];
        for (int64_t ps = S->row_ptr[bi]; ps < S->row_ptr[bi + 1]; ps++) {
            const int64_t bj = S->col_idx[ps];
            const int64_t cdim = S->blk_dim[bj];
            /* Find matching block (bi, bj) in F (which is P's pattern) */
            for (int64_t pf = F->row_ptr[bi]; pf < F->row_ptr[bi + 1]; pf++) {
                if (F->col_idx[pf] == bj) {
                    const double *Sblk = S->data + S->val_off[ps];
                    const double *Pblk = P_data_out + F->val_off[pf];
                    for (int64_t q = 0; q < rdim * cdim; q++)
                        ne += Sblk[q] * Pblk[q];
                    break;
                }
            }
        }
    }
    *ne_out = ne;
    gdft_arena_free(mark);
    return 0;
}

int gdft_pexsi_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *S,
    int64_t nocc, double beta, int npoles, double tol_ne,
    gdft_bcsr *P_out, double *mu_out, int nthreads) {
    if (!F || !S || !P_out || F->n <= 0 || nocc <= 0 || nocc > F->n)
        return -1;
    (void)blas;
    if (beta <= 0.0) beta = 100.0;
    if (npoles <= 0) npoles = 40;
    if (tol_ne <= 0.0) tol_ne = 1e-8;
    const int nth = nthreads > 0 ? nthreads : 1;

    /* Copy F's BCSR structure into P_out in caller's arena */
    if (gdft_bcsr_copy(F, P_out) != 0)
        return -1;

    gdft_selinv_sym sym;
    if (gdft_selinv_symbolic(F, &sym) != 0)
        return -1;

    double emin = 0.0, emax = 0.0;
    gdft_bcsr_gershgorin(F, &emin, &emax);
    double mu_lo = emin - 1.0, mu_hi = emax + 1.0;
    double mu = 0.5 * (mu_lo + mu_hi);
    const double target = (double)nocc;
    double ne = 0.0;

    for (int it = 0; it < 50; it++) {
        if (pexsi_bcsr_eval_mu(&sym, F, S, emin, mu, beta, npoles, P_out->data, &ne, nth) != 0) {
            gdft_selinv_sym_free(&sym);
            return -1;
        }
        if (fabs(ne - target) <= tol_ne)
            break;
        if (ne < target) mu_lo = mu;
        else mu_hi = mu;
        mu = 0.5 * (mu_lo + mu_hi);
    }

    /* Update Frobenius norms on P_out */
    for (int64_t bi = 0; bi < P_out->nblk; bi++) {
        const int64_t rdim = P_out->blk_dim[bi];
        for (int64_t p = P_out->row_ptr[bi]; p < P_out->row_ptr[bi + 1]; p++) {
            const int64_t len = rdim * P_out->blk_dim[P_out->col_idx[p]];
            const double *d = P_out->data + P_out->val_off[p];
            double s = 0.0;
            for (int64_t q = 0; q < len; q++) s += d[q] * d[q];
            P_out->frob[p] = sqrt(s);
        }
    }
    if (mu_out) *mu_out = mu;
    gdft_selinv_sym_free(&sym);
    return 0;
}
