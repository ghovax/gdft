/* Native C11 float64 Maximally Localized Wannier Functions (MLWFs), SMV disentanglement,
 * King-Smith-Vanderbilt Berry-phase polarization, Born effective charges, piezoelectric
 * tensors, FHS Berry curvature & Chern numbers, Wilson-loop Z2 invariants, and Kubo AHC. */
#include "gdft/gdft_wannier.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_trc.h"
#include <math.h>
#include <string.h>
#include <stdatomic.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _WANN_PI = 3.14159265358979323846;
static const double _WANN_TWO_PI = 6.28318530717958647692;

void gdft_wann_cfg_init(gdft_wann_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->conv_tol = GDFT_WANN_CONV_TOL;
    cfg->dis_tol = GDFT_WANN_DIS_TOL;
    cfg->max_iter = GDFT_WANN_MAX_ITER;
    cfg->dis_max_iter = GDFT_WANN_DIS_MAX_ITER;
    cfg->step = GDFT_WANN_STEP;
    cfg->mix = GDFT_WANN_MIX;
    cfg->smear = GDFT_WANN_SMEAR;
    cfg->fd_disp = GDFT_WANN_FD_DISP;
    cfg->fd_strain = GDFT_WANN_FD_STRAIN;
    cfg->use_cg = 1;
    cfg->nthreads = 1;
    cfg->dis_win_min = -1e30;
    cfg->dis_win_max = 1e30;
    cfg->dis_froz_min = 1e30;
    cfg->dis_froz_max = -1e30;
    cfg->eps = GDFT_WANN_EPS;
    cfg->deg_tol = GDFT_WANN_DEG_TOL;
    cfg->shell_tol = GDFT_WANN_SHELL_TOL;
    cfg->zero_tol = GDFT_WANN_ZERO_TOL;
    cfg->shell_sv_tol = GDFT_WANN_SHELL_SV_TOL;
    cfg->shell_res_tol = GDFT_WANN_SHELL_RES_TOL;
    cfg->grad_tol = GDFT_WANN_GRAD_TOL;
}

static gdft_wann_cfg wann_resolve_cfg(const gdft_wann_cfg *cfg) {
    gdft_wann_cfg out;
    gdft_wann_cfg_init(&out);
    if (!cfg)
        return out;
    if (cfg->conv_tol > 0.0)
        out.conv_tol = cfg->conv_tol;
    if (cfg->dis_tol > 0.0)
        out.dis_tol = cfg->dis_tol;
    if (cfg->max_iter >= 0)
        out.max_iter = cfg->max_iter;
    if (cfg->dis_max_iter >= 0)
        out.dis_max_iter = cfg->dis_max_iter;
    if (cfg->step > 0.0)
        out.step = cfg->step;
    if (cfg->mix > 0.0 && cfg->mix <= 1.0)
        out.mix = cfg->mix;
    if (cfg->smear > 0.0)
        out.smear = cfg->smear;
    if (cfg->fd_disp > 0.0)
        out.fd_disp = cfg->fd_disp;
    if (cfg->fd_strain > 0.0)
        out.fd_strain = cfg->fd_strain;
    out.use_cg = cfg->use_cg;
    if (cfg->nthreads > 0)
        out.nthreads = cfg->nthreads;
    out.dis_win_min = cfg->dis_win_min;
    out.dis_win_max = cfg->dis_win_max;
    out.dis_froz_min = cfg->dis_froz_min;
    out.dis_froz_max = cfg->dis_froz_max;
    if (cfg->eps > 0.0)
        out.eps = cfg->eps;
    if (cfg->deg_tol > 0.0)
        out.deg_tol = cfg->deg_tol;
    if (cfg->shell_tol > 0.0)
        out.shell_tol = cfg->shell_tol;
    if (cfg->zero_tol > 0.0)
        out.zero_tol = cfg->zero_tol;
    if (cfg->shell_sv_tol > 0.0)
        out.shell_sv_tol = cfg->shell_sv_tol;
    if (cfg->shell_res_tol > 0.0)
        out.shell_res_tol = cfg->shell_res_tol;
    if (cfg->grad_tol > 0.0)
        out.grad_tol = cfg->grad_tol;
    return out;
}

static inline double wann_wrap_pi(double x) {
    double y = fmod(x + _WANN_PI, _WANN_TWO_PI);
    if (y < 0.0)
        y += _WANN_TWO_PI;
    return y - _WANN_PI;
}

static inline int wann_k_idx(int i0, int i1, int i2, const int nk[3]) {
    return (i0 * nk[1] + i1) * nk[2] + i2;
}

/* Reciprocal lattice vectors B = 2*pi*(A^{-1})^T; returns |det(A)|. */
static double wann_recip_lat(const double a_lat[9], double b_lat[9], double eps) {
    double c0[3], c1[3], c2[3];
    cross3(a_lat + 3, a_lat + 6, c0);
    cross3(a_lat + 6, a_lat + 0, c1);
    cross3(a_lat + 0, a_lat + 3, c2);
    const double det = dot3(a_lat + 0, c0);
    if (fabs(det) < eps)
        return 0.0;
    const double inv = _WANN_TWO_PI / det;
    for (int c = 0; c < 3; c++) {
        b_lat[0 + c] = inv * c0[c];
        b_lat[3 + c] = inv * c1[c];
        b_lat[6 + c] = inv * c2[c];
    }
    return fabs(det);
}

/* Complex matrix multiply C = opA(A) * opB(B) for interleaved float64 arrays.
 * transA: 0 = none, 1 = conjugate transpose; transB: 0 = none, 1 = conjugate transpose. */
static void wann_zgemm(int m, int n, int k, int transA, int transB,
    const double *A, const double *B, double *C) {
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < n; j++) {
            double sr = 0.0, si = 0.0;
            for (int p = 0; p < k; p++) {
                const int ia = transA ? (p * m + i) : (i * k + p);
                const int ib = transB ? (j * k + p) : (p * n + j);
                const double ar = A[2 * ia], ai = transA ? -A[2 * ia + 1] : A[2 * ia + 1];
                const double br = B[2 * ib], bi = transB ? -B[2 * ib + 1] : B[2 * ib + 1];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            C[2 * (i * n + j)] = sr;
            C[2 * (i * n + j) + 1] = si;
        }
    }
}

/* Complex determinant via partial-pivoting Gaussian elimination on an n x n matrix (destroys work). */
static void wann_zdet(int n, double *work, double *re_out, double *im_out) {
    double dr = 1.0, di = 0.0;
    for (int k = 0; k < n; k++) {
        int piv = k;
        double best = 0.0;
        for (int i = k; i < n; i++) {
            const double rr = work[2 * (i * n + k)], ri = work[2 * (i * n + k) + 1];
            const double mag2 = rr * rr + ri * ri;
            if (mag2 > best) {
                best = mag2;
                piv = i;
            }
        }
        if (best < 1e-300) {
            *re_out = 0.0;
            *im_out = 0.0;
            return;
        }
        if (piv != k) {
            for (int j = k; j < n; j++) {
                const double tr = work[2 * (k * n + j)], ti = work[2 * (k * n + j) + 1];
                work[2 * (k * n + j)] = work[2 * (piv * n + j)];
                work[2 * (k * n + j) + 1] = work[2 * (piv * n + j) + 1];
                work[2 * (piv * n + j)] = tr;
                work[2 * (piv * n + j) + 1] = ti;
            }
            dr = -dr;
            di = -di;
        }
        const double pr = work[2 * (k * n + k)], pi = work[2 * (k * n + k) + 1];
        const double nr = dr * pr - di * pi, ni = dr * pi + di * pr;
        dr = nr;
        di = ni;
        const double inv = 1.0 / (pr * pr + pi * pi);
        for (int i = k + 1; i < n; i++) {
            const double ar = work[2 * (i * n + k)], ai = work[2 * (i * n + k) + 1];
            const double fr = (ar * pr + ai * pi) * inv;
            const double fi = (ai * pr - ar * pi) * inv;
            for (int j = k + 1; j < n; j++) {
                const double br = work[2 * (k * n + j)], bi = work[2 * (k * n + j) + 1];
                work[2 * (i * n + j)] -= fr * br - fi * bi;
                work[2 * (i * n + j) + 1] -= fr * bi + fi * br;
            }
        }
    }
    *re_out = dr;
    *im_out = di;
}

/* Matrix exponential exp(A) for an n x n anti-Hermitian matrix A via H = i*A and gdft_zheev_z. */
static int wann_zexpm_ah(const gdft_blas *bl, int n, const double *A, double *E) {
    const gdft_mark mk = gdft_arena_mark();
    const size_t n2 = (size_t)n * (size_t)n;
    double *H = gdft_take(2 * n2 * sizeof(double));
    double *V = gdft_take(2 * n2 * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    if (!H || !V || !w) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            const double ar = 0.5 * (A[2 * (i * n + j)] - A[2 * (j * n + i)]);
            const double ai = 0.5 * (A[2 * (i * n + j) + 1] + A[2 * (j * n + i) + 1]);
            H[2 * (i * n + j)] = -ai;
            H[2 * (i * n + j) + 1] = ar;
        }
    }
    if (gdft_zheev_z(bl, n, H, w, V, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    /* E = V * diag(exp(-i * w)) * V^dagger */
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < n; k++) {
                const double cw = cos(w[k]), sw = -sin(w[k]);
                const double vir = V[2 * (i * n + k)], vii = V[2 * (i * n + k) + 1];
                const double vjr = V[2 * (j * n + k)], vji = -V[2 * (j * n + k) + 1];
                const double pr = vir * cw - vii * sw;
                const double pi = vir * sw + vii * cw;
                sr += pr * vjr - pi * vji;
                si += pr * vji + pi * vjr;
            }
            E[2 * (i * n + j)] = sr;
            E[2 * (i * n + j) + 1] = si;
        }
    }
    gdft_arena_free(mk);
    return 0;
}

/* Polar unitary projection U = M * (M^dagger M)^{-1/2} for m x n (m >= n) complex matrix M. */
static int wann_zpolar(const gdft_blas *bl, int m, int n, const double *M, double eps, double *U) {
    const gdft_mark mk = gdft_arena_mark();
    const size_t n2 = (size_t)n * (size_t)n;
    double *G = gdft_take(2 * n2 * sizeof(double));
    double *V = gdft_take(2 * n2 * sizeof(double));
    double *Sinv = gdft_take(2 * n2 * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    if (!G || !V || !Sinv || !w) {
        gdft_arena_free(mk);
        return -1;
    }
    wann_zgemm(n, n, m, 1, 0, M, M, G);
    if (gdft_zheev_z(bl, n, G, w, V, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < n; k++) {
                const double sc = (w[k] > eps) ? (1.0 / sqrt(w[k])) : 0.0;
                const double vir = V[2 * (i * n + k)], vii = V[2 * (i * n + k) + 1];
                const double vjr = V[2 * (j * n + k)], vji = -V[2 * (j * n + k) + 1];
                sr += sc * (vir * vjr - vii * vji);
                si += sc * (vir * vji + vii * vjr);
            }
            Sinv[2 * (i * n + j)] = sr;
            Sinv[2 * (i * n + j) + 1] = si;
        }
    }
    wann_zgemm(m, n, n, 0, 0, M, Sinv, U);
    gdft_arena_free(mk);
    return 0;
}

/* Eigenphases theta_n in [-pi, pi) of an n x n unitary matrix W via simultaneous Hermitian blocks. */
static int wann_unitary_phases(const gdft_blas *bl, int n, const double *W, double deg_tol, double *theta) {
    if (n == 1) {
        theta[0] = atan2(W[1], W[0]);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    const size_t n2 = (size_t)n * (size_t)n;
    double *Hr = gdft_take(2 * n2 * sizeof(double));
    double *Hi = gdft_take(2 * n2 * sizeof(double));
    double *V = gdft_take(2 * n2 * sizeof(double));
    double *T = gdft_take(2 * n2 * sizeof(double));
    double *M = gdft_take(2 * n2 * sizeof(double));
    double *wr = gdft_take((size_t)n * sizeof(double));
    if (!Hr || !Hi || !V || !T || !M || !wr) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            const double wr1 = W[2 * (i * n + j)], wi1 = W[2 * (i * n + j) + 1];
            const double wr2 = W[2 * (j * n + i)], wi2 = -W[2 * (j * n + i) + 1];
            Hr[2 * (i * n + j)] = 0.5 * (wr1 + wr2);
            Hr[2 * (i * n + j) + 1] = 0.5 * (wi1 + wi2);
            Hi[2 * (i * n + j)] = 0.5 * (wi1 - wi2);
            Hi[2 * (i * n + j) + 1] = -0.5 * (wr1 - wr2);
        }
    }
    if (gdft_zheev_z(bl, n, Hr, wr, V, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    /* Transform Hi into eigenbasis of Hr and resolve degenerate blocks. */
    wann_zgemm(n, n, n, 0, 0, Hi, V, T);
    wann_zgemm(n, n, n, 1, 0, V, T, M);
    int b0 = 0;
    while (b0 < n) {
        int b1 = b0 + 1;
        while (b1 < n && fabs(wr[b1] - wr[b0]) < deg_tol)
            b1++;
        const int bs = b1 - b0;
        if (bs == 1) {
            theta[b0] = atan2(M[2 * (b0 * n + b0)], wr[b0]);
        } else {
            const gdft_mark bmk = gdft_arena_mark();
            double *Hb = gdft_take(2 * (size_t)bs * (size_t)bs * sizeof(double));
            double *wb = gdft_take((size_t)bs * sizeof(double));
            if (!Hb || !wb) {
                gdft_arena_free(bmk);
                gdft_arena_free(mk);
                return -1;
            }
            for (int r = 0; r < bs; r++)
                for (int c = 0; c < bs; c++) {
                    Hb[2 * (r * bs + c)] = M[2 * ((b0 + r) * n + (b0 + c))];
                    Hb[2 * (r * bs + c) + 1] = M[2 * ((b0 + r) * n + (b0 + c)) + 1];
                }
            if (gdft_zheev_z(bl, bs, Hb, wb, NULL, 1) != 0) {
                gdft_arena_free(bmk);
                gdft_arena_free(mk);
                return -1;
            }
            for (int r = 0; r < bs; r++)
                theta[b0 + r] = atan2(wb[r], wr[b0 + r]);
            gdft_arena_free(bmk);
        }
        b0 = b1;
    }
    /* Insertion sort ascending in [-pi, pi). */
    for (int i = 0; i < n; i++) {
        if (theta[i] >= _WANN_PI)
            theta[i] -= _WANN_TWO_PI;
        if (theta[i] < -_WANN_PI)
            theta[i] += _WANN_TWO_PI;
    }
    for (int i = 1; i < n; i++) {
        const double key = theta[i];
        int j = i - 1;
        while (j >= 0 && theta[j] > key) {
            theta[j + 1] = theta[j];
            j--;
        }
        theta[j + 1] = key;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Solve small symmetric linear system A * x = b (dim <= 6) via gdft_eigh_cols pseudoinverse. */
static int wann_solve_shells(const gdft_wann_cfg *c, int m_eq, int n_sh, const double *A,
    const double *rhs, double *w_out) {
    /* Form normal equations (A^T A) w = A^T rhs (n_sh x n_sh, n_sh <= 13). */
    double ata[169] = { 0 };
    double atb[13] = { 0 };
    double evals[13] = { 0 };
    double evecs[169] = { 0 };
    for (int i = 0; i < n_sh; i++) {
        for (int r = 0; r < m_eq; r++)
            atb[i] += A[r * n_sh + i] * rhs[r];
        for (int j = 0; j < n_sh; j++) {
            double s = 0.0;
            for (int r = 0; r < m_eq; r++)
                s += A[r * n_sh + i] * A[r * n_sh + j];
            ata[i * n_sh + j] = s;
        }
    }
    if (gdft_eigh_cols(NULL, n_sh, ata, evals, evecs) != 0)
        return -1;
    const double smax = evals[n_sh - 1];
    if (smax < c->zero_tol)
        return -1;
    for (int i = 0; i < n_sh; i++)
        w_out[i] = 0.0;
    for (int k = 0; k < n_sh; k++) {
        if (evals[k] < c->shell_sv_tol * smax)
            continue;
        double dot = 0.0;
        for (int i = 0; i < n_sh; i++)
            dot += evecs[i * n_sh + k] * atb[i];
        const double coef = dot / evals[k];
        for (int i = 0; i < n_sh; i++)
            w_out[i] += coef * evecs[i * n_sh + k];
    }
    double res2 = 0.0;
    for (int r = 0; r < m_eq; r++) {
        double pred = 0.0;
        for (int i = 0; i < n_sh; i++)
            pred += A[r * n_sh + i] * w_out[i];
        const double d = pred - rhs[r];
        res2 += d * d;
    }
    return (sqrt(res2) < c->shell_res_tol) ? 0 : -1;
}

int gdft_wann_shells(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], double b_lat[9],
    int *nb_out, double *b_cart, double *wb, int *nn_k, int *nn_g) {
    GDFT_SPAN_STAGE(_sp, "wannier", "shells");
    if (!a_lat || !nk || !nb_out || !b_cart || !wb || !nn_k)
        return -1;
    if (nk[0] < 1 || nk[1] < 1 || nk[2] < 1)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    double bmat[9] = { 0 };
    if (wann_recip_lat(a_lat, bmat, wc.eps) <= 0.0)
        return -1;
    if (b_lat)
        memcpy(b_lat, bmat, 9 * sizeof(double));

    int act[3] = { nk[0] > 1, nk[1] > 1, nk[2] > 1 };
    int n_act = act[0] + act[1] + act[2];
    if (n_act == 0)
        return -1;

    /* Orthonormal basis spanning the active reciprocal subspace (columns e_0..e_{n_act-1}). */
    double e_sub[3][3] = { { 0 } };
    int e_cnt = 0;
    for (int d = 0; d < 3; d++) {
        if (!act[d])
            continue;
        double v[3] = { bmat[3 * d], bmat[3 * d + 1], bmat[3 * d + 2] };
        for (int p = 0; p < e_cnt; p++) {
            const double proj = dot3(v, e_sub[p]);
            for (int c = 0; c < 3; c++)
                v[c] -= proj * e_sub[p][c];
        }
        const double vn = sqrt(dot3(v, v));
        if (vn < wc.eps)
            return -1;
        for (int c = 0; c < 3; c++)
            e_sub[e_cnt][c] = v[c] / vn;
        e_cnt++;
    }

    /* Enumerate candidate displacements delta in {-1, 0, 1} on active axes. */
    int cand_d[GDFT_WANN_MAX_NB][3];
    double cand_b[GDFT_WANN_MAX_NB][3];
    double cand_n2[GDFT_WANN_MAX_NB];
    int n_cand = 0;
    for (int d0 = (act[0] ? -1 : 0); d0 <= (act[0] ? 1 : 0); d0++) {
        for (int d1 = (act[1] ? -1 : 0); d1 <= (act[1] ? 1 : 0); d1++) {
            for (int d2 = (act[2] ? -1 : 0); d2 <= (act[2] ? 1 : 0); d2++) {
                if (d0 == 0 && d1 == 0 && d2 == 0)
                    continue;
                double bv[3] = { 0.0, 0.0, 0.0 };
                const double f[3] = { (double)d0 / nk[0], (double)d1 / nk[1], (double)d2 / nk[2] };
                for (int a = 0; a < 3; a++)
                    for (int c = 0; c < 3; c++)
                        bv[c] += f[a] * bmat[3 * a + c];
                cand_d[n_cand][0] = d0;
                cand_d[n_cand][1] = d1;
                cand_d[n_cand][2] = d2;
                cand_b[n_cand][0] = bv[0];
                cand_b[n_cand][1] = bv[1];
                cand_b[n_cand][2] = bv[2];
                cand_n2[n_cand] = dot3(bv, bv);
                n_cand++;
            }
        }
    }

    /* Sort candidates by ascending |b|^2. */
    int ord[GDFT_WANN_MAX_NB];
    for (int i = 0; i < n_cand; i++)
        ord[i] = i;
    for (int i = 1; i < n_cand; i++) {
        const int key = ord[i];
        int j = i - 1;
        while (j >= 0 && cand_n2[ord[j]] > cand_n2[key]) {
            ord[j + 1] = ord[j];
            j--;
        }
        ord[j + 1] = key;
    }

    /* Group candidates into shells of equal |b|^2. */
    int sh_start[14], sh_end[14], n_sh = 0;
    for (int i = 0; i < n_cand;) {
        int j = i + 1;
        while (j < n_cand && fabs(cand_n2[ord[j]] - cand_n2[ord[i]]) < wc.shell_tol * (1.0 + cand_n2[ord[i]]))
            j++;
        sh_start[n_sh] = i;
        sh_end[n_sh] = j;
        n_sh++;
        i = j;
    }

    /* Build symmetric tensor equations in active subspace (m_eq = n_act*(n_act+1)/2). */
    const int m_eq = n_act * (n_act + 1) / 2;
    double rhs[6] = { 0 };
    int erow = 0;
    for (int p = 0; p < n_act; p++)
        for (int q = p; q < n_act; q++)
            rhs[erow++] = (p == q) ? 1.0 : 0.0;

    double w_sh[13] = { 0 };
    int used_sh = 0;
    for (int k_sh = 1; k_sh <= n_sh; k_sh++) {
        double A[6 * 13] = { 0 };
        for (int s = 0; s < k_sh; s++) {
            for (int idx = sh_start[s]; idx < sh_end[s]; idx++) {
                const double *bv = cand_b[ord[idx]];
                double bp[3] = { 0 };
                for (int p = 0; p < n_act; p++)
                    bp[p] = dot3(bv, e_sub[p]);
                int r = 0;
                for (int p = 0; p < n_act; p++)
                    for (int q = p; q < n_act; q++)
                        A[r++ * k_sh + s] += bp[p] * bp[q];
            }
        }
        if (wann_solve_shells(&wc, m_eq, k_sh, A, rhs, w_sh) == 0) {
            int pos = 1;
            for (int s = 0; s < k_sh; s++)
                if (w_sh[s] < -wc.deg_tol)
                    pos = 0;
            if (pos) {
                used_sh = k_sh;
                break;
            }
        }
    }
    if (used_sh == 0)
        return -2;

    int nb = 0;
    int sel_d[GDFT_WANN_MAX_NB][3];
    for (int s = 0; s < used_sh; s++) {
        if (fabs(w_sh[s]) < wc.eps)
            continue;
        for (int idx = sh_start[s]; idx < sh_end[s]; idx++) {
            const int ci = ord[idx];
            sel_d[nb][0] = cand_d[ci][0];
            sel_d[nb][1] = cand_d[ci][1];
            sel_d[nb][2] = cand_d[ci][2];
            b_cart[3 * nb + 0] = cand_b[ci][0];
            b_cart[3 * nb + 1] = cand_b[ci][1];
            b_cart[3 * nb + 2] = cand_b[ci][2];
            wb[nb] = w_sh[s];
            nb++;
        }
    }
    *nb_out = nb;

    for (int i0 = 0; i0 < nk[0]; i0++) {
        for (int i1 = 0; i1 < nk[1]; i1++) {
            for (int i2 = 0; i2 < nk[2]; i2++) {
                const int ik = wann_k_idx(i0, i1, i2, nk);
                for (int ib = 0; ib < nb; ib++) {
                    int n0 = i0 + sel_d[ib][0], g0 = 0;
                    int n1 = i1 + sel_d[ib][1], g1 = 0;
                    int n2 = i2 + sel_d[ib][2], g2 = 0;
                    if (n0 >= nk[0]) { n0 -= nk[0]; g0 = 1; }
                    else if (n0 < 0) { n0 += nk[0]; g0 = -1; }
                    if (n1 >= nk[1]) { n1 -= nk[1]; g1 = 1; }
                    else if (n1 < 0) { n1 += nk[1]; g1 = -1; }
                    if (n2 >= nk[2]) { n2 -= nk[2]; g2 = 1; }
                    else if (n2 < 0) { n2 += nk[2]; g2 = -1; }
                    nn_k[ik * nb + ib] = wann_k_idx(n0, n1, n2, nk);
                    if (nn_g) {
                        nn_g[3 * (ik * nb + ib) + 0] = g0;
                        nn_g[3 * (ik * nb + ib) + 1] = g1;
                        nn_g[3 * (ik * nb + ib) + 2] = g2;
                    }
                }
            }
        }
    }
    return 0;
}

/* Single overlap matrix M = U1^dagger * diag(phase) * U2 (or with metric S_kb). */
static void wann_pair_ovlp(int n_orb, int n_bands, const double *u1, const double *u2,
    const double *s_kb, const double phase_vec[3], const double *orb_pos, double eps, double *m_out) {
    if (s_kb) {
        const gdft_mark mk = gdft_arena_mark();
        double *su = gdft_take(2 * (size_t)n_orb * (size_t)n_bands * sizeof(double));
        if (su) {
            wann_zgemm(n_orb, n_bands, n_orb, 0, 0, s_kb, u2, su);
            wann_zgemm(n_bands, n_bands, n_orb, 1, 0, u1, su, m_out);
        }
        gdft_arena_free(mk);
        return;
    }
    if (!orb_pos || (fabs(phase_vec[0]) < eps && fabs(phase_vec[1]) < eps && fabs(phase_vec[2]) < eps)) {
        wann_zgemm(n_bands, n_bands, n_orb, 1, 0, u1, u2, m_out);
        return;
    }
    for (int m = 0; m < n_bands; m++) {
        for (int n = 0; n < n_bands; n++) {
            double sr = 0.0, si = 0.0;
            for (int a = 0; a < n_orb; a++) {
                const double ph = -dot3(phase_vec, orb_pos + 3 * a);
                const double cp = cos(ph), sp = sin(ph);
                const double u1r = u1[2 * (a * n_bands + m)], u1i = -u1[2 * (a * n_bands + m) + 1];
                const double u2r = u2[2 * (a * n_bands + n)], u2i = u2[2 * (a * n_bands + n) + 1];
                const double pr = u2r * cp - u2i * sp;
                const double pi = u2r * sp + u2i * cp;
                sr += u1r * pr - u1i * pi;
                si += u1r * pi + u1i * pr;
            }
            m_out[2 * (m * n_bands + n)] = sr;
            m_out[2 * (m * n_bands + n) + 1] = si;
        }
    }
}

int gdft_wann_overlaps(const gdft_blas *bl, const gdft_wann_cfg *cfg, int nk_tot, int nb, int n_orb, int n_bands,
    const double *u_z, const double *s_kb_z, const double *b_cart, const double b_lat[9],
    const int *nn_k, const int *nn_g, const double *orb_pos, int gauge, int nthreads,
    double *m_kb_z) {
    GDFT_SPAN_STAGE(_sp, "wannier", "overlaps");
    (void)bl;
    if (nk_tot < 1 || nb < 1 || n_orb < 1 || n_bands < 1 || !u_z || !b_cart || !nn_k || !m_kb_z)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    const int nth = (nthreads > 0) ? nthreads : wc.nthreads;
    (void)nth;
    const size_t u_str = 2 * (size_t)n_orb * (size_t)n_bands;
    const size_t m_str = 2 * (size_t)n_bands * (size_t)n_bands;
    const size_t s_str = 2 * (size_t)n_orb * (size_t)n_orb;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int ik = 0; ik < nk_tot; ik++) {
        for (int ib = 0; ib < nb; ib++) {
            const int jk = nn_k[ik * nb + ib];
            double pvec[3] = { 0.0, 0.0, 0.0 };
            if (gauge == GDFT_WANN_GAUGE_LATTICE) {
                pvec[0] = b_cart[3 * ib + 0];
                pvec[1] = b_cart[3 * ib + 1];
                pvec[2] = b_cart[3 * ib + 2];
            } else if (nn_g && b_lat) {
                const int *gv = nn_g + 3 * (ik * nb + ib);
                for (int c = 0; c < 3; c++)
                    pvec[c] = gv[0] * b_lat[0 + c] + gv[1] * b_lat[3 + c] + gv[2] * b_lat[6 + c];
            }
            const double *s_ptr = s_kb_z ? (s_kb_z + ((size_t)ik * (size_t)nb + (size_t)ib) * s_str) : NULL;
            wann_pair_ovlp(n_orb, n_bands, u_z + (size_t)ik * u_str, u_z + (size_t)jk * u_str,
                s_ptr, pvec, orb_pos, wc.eps, m_kb_z + ((size_t)ik * (size_t)nb + (size_t)ib) * m_str);
        }
    }
    return 0;
}

/* Compute projected subspace overlaps M_sub = U_dis(k)^dagger M(k,b) U_dis(k+b) and Omega_I. */
static double wann_dis_omega_i(int nk_tot, int nb, int n_bands, int n_wann,
    const double *wb, const int *nn_k, const double *m_kb_z, const double *u_dis_z,
    double *m_sub_z) {
    const size_t mb2 = 2 * (size_t)n_bands * (size_t)n_bands;
    const size_t mw2 = 2 * (size_t)n_wann * (size_t)n_wann;
    const size_t ud_str = 2 * (size_t)n_bands * (size_t)n_wann;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take(2 * (size_t)n_bands * (size_t)n_wann * sizeof(double));
    double omega_i = 0.0;
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *uk = u_dis_z + (size_t)ik * ud_str;
        for (int ib = 0; ib < nb; ib++) {
            const int jk = nn_k[ik * nb + ib];
            const double *mkb = m_kb_z + ((size_t)ik * (size_t)nb + (size_t)ib) * mb2;
            const double *uj = u_dis_z + (size_t)jk * ud_str;
            double *msub = m_sub_z + ((size_t)ik * (size_t)nb + (size_t)ib) * mw2;
            wann_zgemm(n_bands, n_wann, n_bands, 0, 0, mkb, uj, tmp);
            wann_zgemm(n_wann, n_wann, n_bands, 1, 0, uk, tmp, msub);
            double fn2 = 0.0;
            for (size_t p = 0; p < mw2; p++)
                fn2 += msub[p] * msub[p];
            omega_i += wb[ib] * ((double)n_wann - fn2);
        }
    }
    gdft_arena_free(mk);
    return omega_i / (double)nk_tot;
}

int gdft_wann_disentangle(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    int nk_tot, int nb, int n_bands, int n_wann,
    const double *wb, const int *nn_k, const double *m_kb_z,
    const double *eigvals, const double *proj_z,
    double *u_dis_z, double *m_sub_z, gdft_wann_dis_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "disentangle");
    if (!cfg || nk_tot < 1 || nb < 1 || n_bands < n_wann || n_wann < 1
        || !wb || !nn_k || !m_kb_z || !u_dis_z || !m_sub_z)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    cfg = &wc;
    const size_t mb2 = 2 * (size_t)n_bands * (size_t)n_bands;
    const size_t ud_str = 2 * (size_t)n_bands * (size_t)n_wann;

    /* Initialize U_dis(k) via polar orthonormalization of proj_z or lowest n_wann bands. */
    for (int ik = 0; ik < nk_tot; ik++) {
        double *uk = u_dis_z + (size_t)ik * ud_str;
        if (proj_z) {
            if (wann_zpolar(bl, n_bands, n_wann, proj_z + (size_t)ik * ud_str, cfg->eps, uk) != 0)
                return -2;
        } else {
            memset(uk, 0, ud_str * sizeof(double));
            for (int w = 0; w < n_wann; w++)
                uk[2 * (w * n_wann + w)] = 1.0;
        }
    }

    if (n_bands == n_wann) {
        const double oi = wann_dis_omega_i(nk_tot, nb, n_bands, n_wann, wb, nn_k, m_kb_z, u_dis_z, m_sub_z);
        if (out) {
            out->omega_i = oi;
            out->iters = 0;
            out->converged = 1;
        }
        return 0;
    }

    const gdft_mark mk = gdft_arena_mark();
    double *z_cur = gdft_take((size_t)nk_tot * mb2 * sizeof(double));
    double *z_prev = gdft_take_zeros((size_t)nk_tot * mb2 * sizeof(double));
    double *u_next = gdft_take((size_t)nk_tot * ud_str * sizeof(double));
    double *mu = gdft_take(2 * (size_t)n_bands * (size_t)n_wann * sizeof(double));
    double *term = gdft_take(mb2 * sizeof(double));
    double *evecs = gdft_take(mb2 * sizeof(double));
    double *evals = gdft_take((size_t)n_bands * sizeof(double));
    int *froz_idx = gdft_take((size_t)n_bands * sizeof(int));
    int *free_idx = gdft_take((size_t)n_bands * sizeof(int));
    if (!z_cur || !z_prev || !u_next || !mu || !term || !evecs || !evals || !froz_idx || !free_idx) {
        gdft_arena_free(mk);
        return -1;
    }

    const int use_froz = (eigvals != NULL && cfg->dis_froz_min <= cfg->dis_froz_max);
    const double mix = (cfg->mix > 0.0 && cfg->mix <= 1.0) ? cfg->mix : GDFT_WANN_MIX;
    double prev_oi = wann_dis_omega_i(nk_tot, nb, n_bands, n_wann, wb, nn_k, m_kb_z, u_dis_z, m_sub_z);
    int it = 0, conv = 0;

    for (it = 1; it <= cfg->dis_max_iter; it++) {
        for (int ik = 0; ik < nk_tot; ik++) {
            double *zk = z_cur + (size_t)ik * mb2;
            memset(zk, 0, mb2 * sizeof(double));
            for (int ib = 0; ib < nb; ib++) {
                const int jk = nn_k[ik * nb + ib];
                const double *mkb = m_kb_z + ((size_t)ik * (size_t)nb + (size_t)ib) * mb2;
                const double *uj = u_dis_z + (size_t)jk * ud_str;
                wann_zgemm(n_bands, n_wann, n_bands, 0, 0, mkb, uj, mu);
                wann_zgemm(n_bands, n_bands, n_wann, 0, 1, mu, mu, term);
                for (size_t p = 0; p < mb2; p++)
                    zk[p] += wb[ib] * term[p];
            }
            if (it > 1) {
                double *zp = z_prev + (size_t)ik * mb2;
                for (size_t p = 0; p < mb2; p++)
                    zk[p] = mix * zk[p] + (1.0 - mix) * zp[p];
            }
            memcpy(z_prev + (size_t)ik * mb2, zk, mb2 * sizeof(double));

            int nf = 0, nr = 0;
            if (use_froz) {
                for (int b = 0; b < n_bands; b++) {
                    const double e = eigvals[ik * n_bands + b];
                    if (e >= cfg->dis_froz_min && e <= cfg->dis_froz_max && nf < n_wann)
                        froz_idx[nf++] = b;
                    else if (e >= cfg->dis_win_min && e <= cfg->dis_win_max)
                        free_idx[nr++] = b;
                }
            } else {
                for (int b = 0; b < n_bands; b++) {
                    if (!eigvals || (eigvals[ik * n_bands + b] >= cfg->dis_win_min
                            && eigvals[ik * n_bands + b] <= cfg->dis_win_max))
                        free_idx[nr++] = b;
                }
            }
            double *un = u_next + (size_t)ik * ud_str;
            memset(un, 0, ud_str * sizeof(double));
            for (int f = 0; f < nf; f++)
                un[2 * (froz_idx[f] * n_wann + f)] = 1.0;

            const int need = n_wann - nf;
            if (need > 0 && nr >= need) {
                const gdft_mark smk = gdft_arena_mark();
                double *zsub = gdft_take(2 * (size_t)nr * (size_t)nr * sizeof(double));
                double *vsub = gdft_take(2 * (size_t)nr * (size_t)nr * sizeof(double));
                double *wsub = gdft_take((size_t)nr * sizeof(double));
                if (!zsub || !vsub || !wsub) {
                    gdft_arena_free(smk);
                    gdft_arena_free(mk);
                    return -1;
                }
                for (int r = 0; r < nr; r++)
                    for (int c = 0; c < nr; c++) {
                        zsub[2 * (r * nr + c)] = zk[2 * (free_idx[r] * n_bands + free_idx[c])];
                        zsub[2 * (r * nr + c) + 1] = zk[2 * (free_idx[r] * n_bands + free_idx[c]) + 1];
                    }
                if (gdft_zheev_z(bl, nr, zsub, wsub, vsub, 1) != 0) {
                    gdft_arena_free(smk);
                    gdft_arena_free(mk);
                    return -2;
                }
                for (int w = 0; w < need; w++) {
                    const int col = nr - 1 - w;
                    for (int r = 0; r < nr; r++) {
                        un[2 * (free_idx[r] * n_wann + (nf + w))] = vsub[2 * (r * nr + col)];
                        un[2 * (free_idx[r] * n_wann + (nf + w)) + 1] = vsub[2 * (r * nr + col) + 1];
                    }
                }
                gdft_arena_free(smk);
            }
        }
        memcpy(u_dis_z, u_next, (size_t)nk_tot * ud_str * sizeof(double));
        const double oi = wann_dis_omega_i(nk_tot, nb, n_bands, n_wann, wb, nn_k, m_kb_z, u_dis_z, m_sub_z);
        if (fabs(oi - prev_oi) < cfg->dis_tol) {
            prev_oi = oi;
            conv = 1;
            break;
        }
        prev_oi = oi;
    }

    if (out) {
        out->omega_i = prev_oi;
        out->iters = it <= cfg->dis_max_iter ? it : cfg->dis_max_iter;
        out->converged = conv;
    }
    gdft_arena_free(mk);
    return 0;
}

/* Rotate overlaps M(k,b) = U(k)^dagger M0(k,b) U(k+b). */
static void wann_rotate_m(int nk_tot, int nb, int nw, const int *nn_k,
    const double *m0, const double *u, double *m_cur) {
    const size_t n2 = 2 * (size_t)nw * (size_t)nw;
    const gdft_mark mk = gdft_arena_mark();
    double *tmp = gdft_take(n2 * sizeof(double));
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *uk = u + (size_t)ik * n2;
        for (int ib = 0; ib < nb; ib++) {
            const int jk = nn_k[ik * nb + ib];
            const double *mk0 = m0 + ((size_t)ik * (size_t)nb + (size_t)ib) * n2;
            double *mc = m_cur + ((size_t)ik * (size_t)nb + (size_t)ib) * n2;
            wann_zgemm(nw, nw, nw, 0, 0, mk0, u + (size_t)jk * n2, tmp);
            wann_zgemm(nw, nw, nw, 1, 0, uk, tmp, mc);
        }
    }
    gdft_arena_free(mk);
}

/* Evaluate Wannier centers, spreads, and anti-Hermitian gradient G(k). */
static void wann_spread_grad(int nk_tot, int nb, int nw, const double *b_cart, const double *wb,
    const double *m_cur, double *centers, double *spreads, gdft_wann_res *res, double *grad) {
    const size_t n2 = 2 * (size_t)nw * (size_t)nw;
    const double inv_nk = 1.0 / (double)nk_tot;
    memset(centers, 0, (size_t)(3 * nw) * sizeof(double));
    for (int ik = 0; ik < nk_tot; ik++) {
        for (int ib = 0; ib < nb; ib++) {
            const double *mc = m_cur + ((size_t)ik * (size_t)nb + (size_t)ib) * n2;
            const double *bv = b_cart + 3 * ib;
            for (int n = 0; n < nw; n++) {
                const double ph = atan2(mc[2 * (n * nw + n) + 1], mc[2 * (n * nw + n)]);
                const double f = -inv_nk * wb[ib] * ph;
                centers[3 * n + 0] += f * bv[0];
                centers[3 * n + 1] += f * bv[1];
                centers[3 * n + 2] += f * bv[2];
            }
        }
    }

    double oi = 0.0, od = 0.0, ood = 0.0;
    if (spreads)
        memset(spreads, 0, (size_t)nw * sizeof(double));
    if (grad)
        memset(grad, 0, (size_t)nk_tot * n2 * sizeof(double));

    const gdft_mark mk = gdft_arena_mark();
    double *R = grad ? gdft_take(n2 * sizeof(double)) : NULL;
    double *T = grad ? gdft_take(n2 * sizeof(double)) : NULL;

    for (int ik = 0; ik < nk_tot; ik++) {
        double *gk = grad ? (grad + (size_t)ik * n2) : NULL;
        for (int ib = 0; ib < nb; ib++) {
            const double *mc = m_cur + ((size_t)ik * (size_t)nb + (size_t)ib) * n2;
            const double *bv = b_cart + 3 * ib;
            double m_frob2 = 0.0;
            for (int m = 0; m < nw; m++) {
                for (int n = 0; n < nw; n++) {
                    const double mr = mc[2 * (m * nw + n)], mi = mc[2 * (m * nw + n) + 1];
                    const double mag2 = mr * mr + mi * mi;
                    m_frob2 += mag2;
                    if (m != n)
                        ood += inv_nk * wb[ib] * mag2;
                }
            }
            oi += inv_nk * wb[ib] * ((double)nw - m_frob2);
            for (int n = 0; n < nw; n++) {
                const double mr = mc[2 * (n * nw + n)], mi = mc[2 * (n * nw + n) + 1];
                const double mag2 = mr * mr + mi * mi;
                const double ph = atan2(mi, mr);
                const double qn = ph + dot3(bv, centers + 3 * n);
                od += inv_nk * wb[ib] * qn * qn;
                if (spreads)
                    spreads[n] += inv_nk * wb[ib] * ((1.0 - mag2) + qn * qn);
                if (gk) {
                    const double inv_d = (mag2 > 1e-28) ? (1.0 / mag2) : 0.0;
                    for (int m = 0; m < nw; m++) {
                        const double amr = mc[2 * (m * nw + n)], ami = mc[2 * (m * nw + n) + 1];
                        R[2 * (m * nw + n)] = amr * mr + ami * mi;
                        R[2 * (m * nw + n) + 1] = ami * mr - amr * mi;
                        const double rr = (amr * mr + ami * mi) * inv_d;
                        const double ri = (ami * mr - amr * mi) * inv_d;
                        T[2 * (m * nw + n)] = rr * qn;
                        T[2 * (m * nw + n) + 1] = ri * qn;
                    }
                }
            }
            if (gk) {
                const double fac = 4.0 * inv_nk * wb[ib];
                for (int m = 0; m < nw; m++) {
                    for (int n = 0; n < nw; n++) {
                        /* A[R] = (R - R^dagger)/2, S[T] = (T + T^dagger)/(2i) */
                        const double ar = 0.5 * (R[2 * (m * nw + n)] - R[2 * (n * nw + m)]);
                        const double ai = 0.5 * (R[2 * (m * nw + n) + 1] + R[2 * (n * nw + m) + 1]);
                        const double sr = 0.5 * (T[2 * (m * nw + n) + 1] - T[2 * (n * nw + m) + 1]);
                        const double si = -0.5 * (T[2 * (m * nw + n)] + T[2 * (n * nw + m)]);
                        /* True gradient G = 4/Nk * sum_b w_b (-A[R] + S[T]). */
                        gk[2 * (m * nw + n)] += fac * (-ar + sr);
                        gk[2 * (m * nw + n) + 1] += fac * (-ai + si);
                    }
                }
            }
        }
    }
    if (res) {
        res->omega_i = oi;
        res->omega_d = od;
        res->omega_od = ood;
        res->omega_total = oi + od + ood;
    }
    gdft_arena_free(mk);
}

/* BFS parallel-transport gauge alignment: sets U(k') = polar(M0(k,b)^dagger U(k)) so links start smooth. */
static void wann_parallel_transport(const gdft_blas *bl, int nk_tot, int nb, int nw,
    const int *nn_k, const double *m0, double eps, double *u_z) {
    const size_t n2 = 2 * (size_t)nw * (size_t)nw;
    const gdft_mark mk = gdft_arena_mark();
    int *vis = gdft_take_zeros((size_t)nk_tot * sizeof(int));
    int *queue = gdft_take((size_t)nk_tot * sizeof(int));
    double *raw = gdft_take(n2 * sizeof(double));
    if (!vis || !queue || !raw) {
        gdft_arena_free(mk);
        return;
    }
    memset(u_z, 0, (size_t)nk_tot * n2 * sizeof(double));
    for (int n = 0; n < nw; n++)
        u_z[2 * (n * nw + n)] = 1.0;
    vis[0] = 1;
    int head = 0, tail = 0;
    queue[tail++] = 0;
    while (head < tail) {
        const int ik = queue[head++];
        const double *uk = u_z + (size_t)ik * n2;
        for (int ib = 0; ib < nb; ib++) {
            const int jk = nn_k[ik * nb + ib];
            if (vis[jk])
                continue;
            vis[jk] = 1;
            const double *mk0 = m0 + ((size_t)ik * (size_t)nb + (size_t)ib) * n2;
            /* raw = M0(k,b)^dagger * U(k) so U(k)^dagger * M0 * U(k') is positive semi-definite. */
            wann_zgemm(nw, nw, nw, 1, 0, mk0, uk, raw);
            if (wann_zpolar(bl, nw, nw, raw, eps, u_z + (size_t)jk * n2) != 0) {
                for (int n = 0; n < nw; n++)
                    u_z[(size_t)jk * n2 + 2 * (n * nw + n)] = 1.0;
            }
            queue[tail++] = jk;
        }
    }
    gdft_arena_free(mk);
}

/* Evaluate trial unitary step U_try(k) = U(k) * exp(alpha * D(k)) and its spread. */
static int wann_trial_step(const gdft_blas *bl, int nk_tot, int nb, int nw,
    const double *b_cart, const double *wb, const int *nn_k,
    const double *m_kb_z, const double *u_z, const double *dir, double alpha,
    double *a_step, double *exp_a, double *u_try, double *m_cur,
    double *ctr, double *spr, gdft_wann_res *res) {
    const size_t n2 = 2 * (size_t)nw * (size_t)nw;
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *dk = dir + (size_t)ik * n2;
        for (size_t p = 0; p < n2; p++)
            a_step[p] = alpha * dk[p];
        if (wann_zexpm_ah(bl, nw, a_step, exp_a) != 0)
            return -1;
        wann_zgemm(nw, nw, nw, 0, 0, u_z + (size_t)ik * n2, exp_a, u_try + (size_t)ik * n2);
    }
    wann_rotate_m(nk_tot, nb, nw, nn_k, m_kb_z, u_try, m_cur);
    wann_spread_grad(nk_tot, nb, nw, b_cart, wb, m_cur, ctr, spr, res, NULL);
    return 0;
}

int gdft_wann_localize(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    int nk_tot, int nb, int n_wann,
    const double *b_cart, const double *wb, const int *nn_k,
    const double *m_kb_z, double *u_z, int identity_init,
    double *centers, double *spreads, gdft_wann_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "localize");
    if (!cfg || nk_tot < 1 || nb < 1 || n_wann < 1 || !b_cart || !wb || !nn_k || !m_kb_z || !u_z)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    cfg = &wc;
    const size_t n2 = 2 * (size_t)n_wann * (size_t)n_wann;
    if (identity_init) {
        if (cfg->max_iter > 0) {
            wann_parallel_transport(bl, nk_tot, nb, n_wann, nn_k, m_kb_z, cfg->eps, u_z);
        } else {
            memset(u_z, 0, (size_t)nk_tot * n2 * sizeof(double));
            for (int ik = 0; ik < nk_tot; ik++)
                for (int n = 0; n < n_wann; n++)
                    u_z[(size_t)ik * n2 + 2 * (n * n_wann + n)] = 1.0;
        }
    }

    const gdft_mark mk = gdft_arena_mark();
    double *m_cur = gdft_take((size_t)nk_tot * (size_t)nb * n2 * sizeof(double));
    double *grad = gdft_take((size_t)nk_tot * n2 * sizeof(double));
    double *g_prev = gdft_take_zeros((size_t)nk_tot * n2 * sizeof(double));
    double *dir = gdft_take_zeros((size_t)nk_tot * n2 * sizeof(double));
    double *u_try = gdft_take((size_t)nk_tot * n2 * sizeof(double));
    double *exp_a = gdft_take(n2 * sizeof(double));
    double *a_step = gdft_take(n2 * sizeof(double));
    double *ctr = gdft_take((size_t)(3 * n_wann) * sizeof(double));
    double *spr = gdft_take((size_t)n_wann * sizeof(double));
    if (!m_cur || !grad || !g_prev || !dir || !u_try || !exp_a || !a_step || !ctr || !spr) {
        gdft_arena_free(mk);
        return -1;
    }

    double wsum = 0.0;
    for (int ib = 0; ib < nb; ib++)
        wsum += wb[ib];
    const double alpha_base = (wsum > cfg->eps) ? (cfg->step * (double)nk_tot / (4.0 * wsum)) : cfg->step;

    gdft_wann_res cur_res = { 0 };
    wann_rotate_m(nk_tot, nb, n_wann, nn_k, m_kb_z, u_z, m_cur);
    wann_spread_grad(nk_tot, nb, n_wann, b_cart, wb, m_cur, ctr, spr, &cur_res, grad);

    const size_t gtot = (size_t)nk_tot * n2;
    double gnorm = 0.0;
    for (size_t p = 0; p < gtot; p++)
        gnorm += grad[p] * grad[p];
    gnorm = sqrt(gnorm);
    cur_res.grad_norm = gnorm;

    int it = 0, conv = (gnorm < cfg->grad_tol);
    for (it = 1; !conv && it <= cfg->max_iter; it++) {
        double beta = 0.0;
        if (cfg->use_cg && it > 1) {
            double num = 0.0, den = 0.0;
            for (size_t p = 0; p < gtot; p++) {
                num += grad[p] * (grad[p] - g_prev[p]);
                den += g_prev[p] * g_prev[p];
            }
            if (den > 1e-30 && num > 0.0)
                beta = num / den;
        }
        double dg_dot = 0.0;
        for (size_t p = 0; p < gtot; p++) {
            dir[p] = -grad[p] + beta * dir[p];
            dg_dot += dir[p] * grad[p];
        }
        if (dg_dot >= 0.0) {
            beta = 0.0;
            dg_dot = 0.0;
            for (size_t p = 0; p < gtot; p++) {
                dir[p] = -grad[p];
                dg_dot += dir[p] * grad[p];
            }
        }

        double alpha = alpha_base;
        gdft_wann_res try_res = cur_res;
        int accepted = 0;
        if (wann_trial_step(bl, nk_tot, nb, n_wann, b_cart, wb, nn_k, m_kb_z, u_z, dir,
                alpha, a_step, exp_a, u_try, m_cur, ctr, spr, &try_res) == 0) {
            const double denom = 2.0 * (try_res.omega_total - cur_res.omega_total - dg_dot * alpha);
            if (denom > cfg->zero_tol) {
                double a_opt = -(dg_dot * alpha * alpha) / denom;
                if (a_opt > 0.0) {
                    if (a_opt > 16.0 * alpha_base)
                        a_opt = 16.0 * alpha_base;
                    gdft_wann_res opt_res = cur_res;
                    if (wann_trial_step(bl, nk_tot, nb, n_wann, b_cart, wb, nn_k, m_kb_z, u_z, dir,
                            a_opt, a_step, exp_a, u_try, m_cur, ctr, spr, &opt_res) == 0
                        && opt_res.omega_total <= cur_res.omega_total + cfg->eps
                        && opt_res.omega_total <= try_res.omega_total) {
                        try_res = opt_res;
                        accepted = 1;
                    }
                }
            }
        }
        for (int ls = 0; !accepted && ls < 16; ls++) {
            if (wann_trial_step(bl, nk_tot, nb, n_wann, b_cart, wb, nn_k, m_kb_z, u_z, dir,
                    alpha, a_step, exp_a, u_try, m_cur, ctr, spr, &try_res) == 0
                && try_res.omega_total <= cur_res.omega_total + cfg->eps) {
                accepted = 1;
                break;
            }
            alpha *= 0.5;
        }
        if (!accepted && beta > 0.0) {
            for (size_t p = 0; p < gtot; p++)
                dir[p] = -grad[p];
            alpha = alpha_base;
            for (int ls = 0; ls < 16; ls++) {
                if (wann_trial_step(bl, nk_tot, nb, n_wann, b_cart, wb, nn_k, m_kb_z, u_z, dir,
                        alpha, a_step, exp_a, u_try, m_cur, ctr, spr, &try_res) == 0
                    && try_res.omega_total <= cur_res.omega_total + cfg->eps) {
                    accepted = 1;
                    break;
                }
                alpha *= 0.5;
            }
        }
        if (!accepted)
            break;

        const double d_omega = fabs(cur_res.omega_total - try_res.omega_total);
        memcpy(u_z, u_try, gtot * sizeof(double));
        memcpy(g_prev, grad, gtot * sizeof(double));
        wann_spread_grad(nk_tot, nb, n_wann, b_cart, wb, m_cur, ctr, spr, &cur_res, grad);
        gnorm = 0.0;
        for (size_t p = 0; p < gtot; p++)
            gnorm += grad[p] * grad[p];
        gnorm = sqrt(gnorm);
        cur_res.grad_norm = gnorm;
        if (d_omega < cfg->conv_tol || gnorm < cfg->grad_tol) {
            conv = 1;
            break;
        }
    }

    if (centers)
        memcpy(centers, ctr, (size_t)(3 * n_wann) * sizeof(double));
    if (spreads)
        memcpy(spreads, spr, (size_t)n_wann * sizeof(double));
    if (out) {
        *out = cur_res;
        out->iters = it <= cfg->max_iter ? it : cfg->max_iter;
        out->converged = conv;
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_wann_ham_r(const double a_lat[9], const int nk[3], int n_bands, int n_wann,
    const double *eigvals, const double *u_tot_z,
    int *r_int, double *r_cart, double *ham_r_z) {
    GDFT_SPAN_STAGE(_sp, "wannier", "ham_r");
    if (!a_lat || !nk || nk[0] < 1 || nk[1] < 1 || nk[2] < 1
        || n_bands < n_wann || n_wann < 1 || !eigvals || !u_tot_z || !r_int || !r_cart || !ham_r_z)
        return -1;
    const int nk_tot = nk[0] * nk[1] * nk[2];
    const size_t nw2 = 2 * (size_t)n_wann * (size_t)n_wann;
    const size_t ut_str = 2 * (size_t)n_bands * (size_t)n_wann;

    const gdft_mark mk = gdft_arena_mark();
    double *hw_k = gdft_take((size_t)nk_tot * nw2 * sizeof(double));
    if (!hw_k) {
        gdft_arena_free(mk);
        return -1;
    }

    /* H^{(W)}(k) = U_tot(k)^dagger * diag(eps(k)) * U_tot(k). */
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *uk = u_tot_z + (size_t)ik * ut_str;
        const double *ek = eigvals + (size_t)ik * (size_t)n_bands;
        double *hk = hw_k + (size_t)ik * nw2;
        for (int m = 0; m < n_wann; m++) {
            for (int n = 0; n < n_wann; n++) {
                double sr = 0.0, si = 0.0;
                for (int b = 0; b < n_bands; b++) {
                    const double ur = uk[2 * (b * n_wann + m)], ui = -uk[2 * (b * n_wann + m) + 1];
                    const double vr = uk[2 * (b * n_wann + n)], vi = uk[2 * (b * n_wann + n) + 1];
                    sr += ek[b] * (ur * vr - ui * vi);
                    si += ek[b] * (ur * vi + ui * vr);
                }
                hk[2 * (m * n_wann + n)] = sr;
                hk[2 * (m * n_wann + n) + 1] = si;
            }
        }
    }

    /* Centered integer lattice grid R_r in [-floor(N/2), floor((N-1)/2)]. */
    const double inv_nk = 1.0 / (double)nk_tot;
    int ir = 0;
    for (int r0 = -(nk[0] / 2); r0 <= (nk[0] - 1) / 2; r0++) {
        for (int r1 = -(nk[1] / 2); r1 <= (nk[1] - 1) / 2; r1++) {
            for (int r2 = -(nk[2] / 2); r2 <= (nk[2] - 1) / 2; r2++, ir++) {
                r_int[3 * ir + 0] = r0;
                r_int[3 * ir + 1] = r1;
                r_int[3 * ir + 2] = r2;
                for (int c = 0; c < 3; c++)
                    r_cart[3 * ir + c] = r0 * a_lat[0 + c] + r1 * a_lat[3 + c] + r2 * a_lat[6 + c];
                double *hr = ham_r_z + (size_t)ir * nw2;
                memset(hr, 0, nw2 * sizeof(double));
                for (int i0 = 0; i0 < nk[0]; i0++) {
                    for (int i1 = 0; i1 < nk[1]; i1++) {
                        for (int i2 = 0; i2 < nk[2]; i2++) {
                            const int ik = wann_k_idx(i0, i1, i2, nk);
                            const double ph = -_WANN_TWO_PI * ((double)(i0 * r0) / nk[0]
                                + (double)(i1 * r1) / nk[1] + (double)(i2 * r2) / nk[2]);
                            const double cp = cos(ph) * inv_nk, sp = sin(ph) * inv_nk;
                            const double *hk = hw_k + (size_t)ik * nw2;
                            for (int p = 0; p < n_wann * n_wann; p++) {
                                hr[2 * p] += hk[2 * p] * cp - hk[2 * p + 1] * sp;
                                hr[2 * p + 1] += hk[2 * p] * sp + hk[2 * p + 1] * cp;
                            }
                        }
                    }
                }
            }
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_wann_interp(const gdft_blas *bl, int nr, int n_wann,
    const int *r_int, const double *ham_r_z,
    int nk_q, const double *kpts_frac, int nthreads,
    double *eig_out, double *vec_out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "interp");
    if (nr < 1 || n_wann < 1 || nk_q < 1 || !r_int || !ham_r_z || !kpts_frac || !eig_out)
        return -1;
    const int nth = (nthreads > 0) ? nthreads : 1;
    (void)nth;
    const size_t nw2 = 2 * (size_t)n_wann * (size_t)n_wann;
    _Atomic int fail = 0;

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int iq = 0; iq < nk_q; iq++) {
        const gdft_mark mk = gdft_arena_mark();
        double *hk = gdft_take_zeros(nw2 * sizeof(double));
        if (!hk) {
            atomic_store_explicit(&fail, 1, memory_order_relaxed);
            gdft_arena_free(mk);
            continue;
        }
        const double *kf = kpts_frac + 3 * iq;
        for (int ir = 0; ir < nr; ir++) {
            const int *rv = r_int + 3 * ir;
            const double ph = _WANN_TWO_PI * (kf[0] * rv[0] + kf[1] * rv[1] + kf[2] * rv[2]);
            const double cp = cos(ph), sp = sin(ph);
            const double *hr = ham_r_z + (size_t)ir * nw2;
            for (int p = 0; p < n_wann * n_wann; p++) {
                hk[2 * p] += hr[2 * p] * cp - hr[2 * p + 1] * sp;
                hk[2 * p + 1] += hr[2 * p] * sp + hr[2 * p + 1] * cp;
            }
        }
        double *vk = vec_out ? (vec_out + (size_t)iq * nw2) : NULL;
        if (gdft_zheev_z(bl, n_wann, hk, eig_out + (size_t)iq * (size_t)n_wann, vk, 1) != 0)
            atomic_store_explicit(&fail, 1, memory_order_relaxed);
        gdft_arena_free(mk);
    }
    return fail ? -2 : 0;
}

/* Compute link overlap M(k1, k2) between two k-points along a single grid step. */
static void wann_link_m(int n_orb, int n_occ, const double *u1, const double *u2,
    const double *s_step, const double b_step[3], const double g_shift[3],
    const double *orb_pos, int gauge, double eps, double *m_out) {
    double pvec[3] = { 0.0, 0.0, 0.0 };
    if (gauge == GDFT_WANN_GAUGE_LATTICE) {
        pvec[0] = b_step[0];
        pvec[1] = b_step[1];
        pvec[2] = b_step[2];
    } else if (g_shift) {
        pvec[0] = g_shift[0];
        pvec[1] = g_shift[1];
        pvec[2] = g_shift[2];
    }
    wann_pair_ovlp(n_orb, n_occ, u1, u2, s_step, pvec, orb_pos, eps, m_out);
}

int gdft_wann_berry_pol(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], int n_orb, int n_occ,
    const double *u_z, const double *s_step_z, const double *orb_pos, int gauge,
    double spin_deg, int natm, const double *z_ion, const double *xyz,
    gdft_wann_pol_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "berry_pol");
    if (!a_lat || !nk || nk[0] < 1 || nk[1] < 1 || nk[2] < 1
        || n_orb < 1 || n_occ < 1 || !u_z || !out)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    memset(out, 0, sizeof(*out));
    double b_lat[9] = { 0 };
    const double vol = wann_recip_lat(a_lat, b_lat, wc.eps);
    if (vol <= 0.0)
        return -1;
    out->volume = vol;
    const double gs = (spin_deg > 0.0) ? spin_deg : 2.0;

    const int nk_tot = nk[0] * nk[1] * nk[2];
    const size_t u_str = 2 * (size_t)n_orb * (size_t)n_occ;
    const size_t s_str = 2 * (size_t)n_orb * (size_t)n_orb;
    const size_t m_str = 2 * (size_t)n_occ * (size_t)n_occ;
    const gdft_mark mk = gdft_arena_mark();
    double *m_buf = gdft_take(m_str * sizeof(double));
    if (!m_buf) {
        gdft_arena_free(mk);
        return -1;
    }

    for (int ax = 0; ax < 3; ax++) {
        for (int c = 0; c < 3; c++)
            out->pol_quant[3 * ax + c] = (gs / vol) * a_lat[3 * ax + c];
        if (nk[ax] <= 1) {
            out->berry_phase[ax] = 0.0;
            continue;
        }
        const int ax1 = (ax + 1) % 3, ax2 = (ax + 2) % 3;
        const int n_str = nk[ax1] * nk[ax2];
        double b_step[3] = { b_lat[3 * ax] / nk[ax], b_lat[3 * ax + 1] / nk[ax], b_lat[3 * ax + 2] / nk[ax] };
        double phi_ref = 0.0, phi_sum = 0.0;
        int s_idx = 0;
        for (int j1 = 0; j1 < nk[ax1]; j1++) {
            for (int j2 = 0; j2 < nk[ax2]; j2++, s_idx++) {
                double prod_r = 1.0, prod_i = 0.0;
                for (int j = 0; j < nk[ax]; j++) {
                    int idx1[3], idx2[3];
                    idx1[ax] = j; idx1[ax1] = j1; idx1[ax2] = j2;
                    idx2[ax] = (j + 1) % nk[ax]; idx2[ax1] = j1; idx2[ax2] = j2;
                    const int k1 = wann_k_idx(idx1[0], idx1[1], idx1[2], nk);
                    const int k2 = wann_k_idx(idx2[0], idx2[1], idx2[2], nk);
                    double g_sh[3] = { 0.0, 0.0, 0.0 };
                    if (j + 1 == nk[ax]) {
                        g_sh[0] = b_lat[3 * ax + 0];
                        g_sh[1] = b_lat[3 * ax + 1];
                        g_sh[2] = b_lat[3 * ax + 2];
                    }
                    const double *sp = s_step_z ? (s_step_z + ((size_t)ax * (size_t)nk_tot + (size_t)k1) * s_str) : NULL;
                    wann_link_m(n_orb, n_occ, u_z + (size_t)k1 * u_str, u_z + (size_t)k2 * u_str,
                        sp, b_step, g_sh, orb_pos, gauge, wc.eps, m_buf);
                    double dr = 0.0, di = 0.0;
                    wann_zdet(n_occ, m_buf, &dr, &di);
                    const double mag = hypot(dr, di);
                    if (mag > 1e-300) {
                        dr /= mag;
                        di /= mag;
                    }
                    const double nr = prod_r * dr - prod_i * di;
                    const double ni = prod_r * di + prod_i * dr;
                    prod_r = nr;
                    prod_i = ni;
                }
                double phi = -atan2(prod_i, prod_r);
                if (s_idx == 0) {
                    phi_ref = phi;
                } else {
                    phi = phi_ref + wann_wrap_pi(phi - phi_ref);
                }
                phi_sum += phi;
            }
        }
        const double phi_avg = wann_wrap_pi(phi_sum / (double)n_str);
        out->berry_phase[ax] = phi_avg;
        for (int c = 0; c < 3; c++)
            out->pol_el[c] += -(gs / (_WANN_TWO_PI * vol)) * phi_avg * a_lat[3 * ax + c];
    }

    if (natm > 0 && z_ion && xyz) {
        for (int a = 0; a < natm; a++)
            for (int c = 0; c < 3; c++)
                out->pol_ion[c] += (z_ion[a] / vol) * xyz[3 * a + c];
    }

    /* Wrap total polarization into [-0.5, 0.5) of each active polarization quantum. */
    double ptot[3] = {
        out->pol_el[0] + out->pol_ion[0],
        out->pol_el[1] + out->pol_ion[1],
        out->pol_el[2] + out->pol_ion[2]
    };
    double frac[3] = { 0.0, 0.0, 0.0 };
    for (int ax = 0; ax < 3; ax++) {
        const double q = dot3(ptot, b_lat + 3 * ax) * (vol / (gs * _WANN_TWO_PI));
        frac[ax] = (nk[ax] > 1) ? (q - round(q)) : q;
    }
    for (int c = 0; c < 3; c++) {
        out->pol_tot[c] = 0.0;
        for (int ax = 0; ax < 3; ax++)
            out->pol_tot[c] += frac[ax] * out->pol_quant[3 * ax + c];
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_wann_chern(const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3], int ax1, int ax2,
    int slice_idx, int n_orb, int n_occ, const double *u_z, const double *orb_pos, int gauge,
    double *curv_out, gdft_wann_chern_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "chern");
    if (!a_lat || !nk || ax1 < 0 || ax1 > 2 || ax2 < 0 || ax2 > 2 || ax1 == ax2
        || n_orb < 1 || n_occ < 1 || !u_z || !out)
        return -1;
    const int ax3 = 3 - ax1 - ax2;
    if (nk[ax1] < 2 || nk[ax2] < 2 || slice_idx < 0 || slice_idx >= nk[ax3])
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    double b_lat[9] = { 0 };
    if (wann_recip_lat(a_lat, b_lat, wc.eps) <= 0.0)
        return -1;
    double bx[3];
    cross3(b_lat + 3 * ax1, b_lat + 3 * ax2, bx);
    const double area_bz = sqrt(dot3(bx, bx));
    const double d_area = area_bz / (double)(nk[ax1] * nk[ax2]);

    const int n1 = nk[ax1], n2 = nk[ax2];
    const size_t u_str = 2 * (size_t)n_orb * (size_t)n_occ;
    const size_t m_str = 2 * (size_t)n_occ * (size_t)n_occ;
    const gdft_mark mk = gdft_arena_mark();
    double *u1_r = gdft_take((size_t)(n1 * n2) * sizeof(double));
    double *u1_i = gdft_take((size_t)(n1 * n2) * sizeof(double));
    double *u2_r = gdft_take((size_t)(n1 * n2) * sizeof(double));
    double *u2_i = gdft_take((size_t)(n1 * n2) * sizeof(double));
    double *m_buf = gdft_take(m_str * sizeof(double));
    if (!u1_r || !u1_i || !u2_r || !u2_i || !m_buf) {
        gdft_arena_free(mk);
        return -1;
    }

    double b1[3] = { b_lat[3 * ax1] / n1, b_lat[3 * ax1 + 1] / n1, b_lat[3 * ax1 + 2] / n1 };
    double b2[3] = { b_lat[3 * ax2] / n2, b_lat[3 * ax2 + 1] / n2, b_lat[3 * ax2 + 2] / n2 };

    for (int i = 0; i < n1; i++) {
        for (int j = 0; j < n2; j++) {
            int idx[3], idx_1[3], idx_2[3];
            idx[ax1] = i; idx[ax2] = j; idx[ax3] = slice_idx;
            idx_1[ax1] = (i + 1) % n1; idx_1[ax2] = j; idx_1[ax3] = slice_idx;
            idx_2[ax1] = i; idx_2[ax2] = (j + 1) % n2; idx_2[ax3] = slice_idx;
            const int k0 = wann_k_idx(idx[0], idx[1], idx[2], nk);
            const int k1 = wann_k_idx(idx_1[0], idx_1[1], idx_1[2], nk);
            const int k2 = wann_k_idx(idx_2[0], idx_2[1], idx_2[2], nk);
            double g1[3] = { 0, 0, 0 }, g2[3] = { 0, 0, 0 };
            if (i + 1 == n1)
                memcpy(g1, b_lat + 3 * ax1, 3 * sizeof(double));
            if (j + 1 == n2)
                memcpy(g2, b_lat + 3 * ax2, 3 * sizeof(double));

            double dr = 0.0, di = 0.0, mag = 0.0;
            wann_link_m(n_orb, n_occ, u_z + (size_t)k0 * u_str, u_z + (size_t)k1 * u_str,
                NULL, b1, g1, orb_pos, gauge, wc.eps, m_buf);
            wann_zdet(n_occ, m_buf, &dr, &di);
            mag = hypot(dr, di);
            u1_r[i * n2 + j] = (mag > 1e-300) ? (dr / mag) : 1.0;
            u1_i[i * n2 + j] = (mag > 1e-300) ? (di / mag) : 0.0;

            wann_link_m(n_orb, n_occ, u_z + (size_t)k0 * u_str, u_z + (size_t)k2 * u_str,
                NULL, b2, g2, orb_pos, gauge, wc.eps, m_buf);
            wann_zdet(n_occ, m_buf, &dr, &di);
            mag = hypot(dr, di);
            u2_r[i * n2 + j] = (mag > 1e-300) ? (dr / mag) : 1.0;
            u2_i[i * n2 + j] = (mag > 1e-300) ? (di / mag) : 0.0;
        }
    }

    double f_sum = 0.0, max_p = 0.0;
    for (int i = 0; i < n1; i++) {
        const int ip = (i + 1) % n1;
        for (int j = 0; j < n2; j++) {
            const int jp = (j + 1) % n2;
            /* Plaquette P = U1(i,j) * U2(i+1,j) * conj(U1(i,j+1)) * conj(U2(i,j)). */
            const double a_r = u1_r[i * n2 + j], a_i = u1_i[i * n2 + j];
            const double b_r = u2_r[ip * n2 + j], b_i = u2_i[ip * n2 + j];
            const double c_r = u1_r[i * n2 + jp], c_i = -u1_i[i * n2 + jp];
            const double d_r = u2_r[i * n2 + j], d_i = -u2_i[i * n2 + j];
            const double ab_r = a_r * b_r - a_i * b_i, ab_i = a_r * b_i + a_i * b_r;
            const double cd_r = c_r * d_r - c_i * d_i, cd_i = c_r * d_i + c_i * d_r;
            const double pr = ab_r * cd_r - ab_i * cd_i;
            const double pi = ab_r * cd_i + ab_i * cd_r;
            const double f12 = atan2(pi, pr);
            f_sum += f12;
            if (fabs(f12) > max_p)
                max_p = fabs(f12);
            if (curv_out)
                curv_out[i * n2 + j] = (d_area > wc.eps) ? (f12 / d_area) : f12;
        }
    }
    out->chern = f_sum / _WANN_TWO_PI;
    out->chern_int = (int)llround(out->chern);
    out->max_plaq = max_p;
    out->area_bz = area_bz;
    gdft_arena_free(mk);
    return 0;
}

/* Find center z in [-pi, pi) and width of the largest circular gap among sorted WCCs. */
static double wann_largest_gap(int n, const double *wcc, double *z_out) {
    double best_gap = -1.0, best_z = 0.0;
    for (int i = 0; i < n; i++) {
        const double t0 = wcc[i];
        const double t1 = (i + 1 < n) ? wcc[i + 1] : (wcc[0] + _WANN_TWO_PI);
        const double gap = t1 - t0;
        if (gap > best_gap) {
            best_gap = gap;
            best_z = wann_wrap_pi(t0 + 0.5 * gap);
        }
    }
    *z_out = best_z;
    return best_gap;
}

int gdft_wann_wilson_z2(const gdft_blas *bl, const gdft_wann_cfg *cfg, const double a_lat[9], const int nk[3],
    int ax1, int ax2, int slice_idx, int n_orb, int n_occ,
    const double *u_z, const double *orb_pos, int gauge,
    double *wcc_out, gdft_wann_z2_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "wilson_z2");
    if (!a_lat || !nk || ax1 < 0 || ax1 > 2 || ax2 < 0 || ax2 > 2 || ax1 == ax2
        || n_orb < 1 || n_occ < 1 || !u_z || !out)
        return -1;
    const int ax3 = 3 - ax1 - ax2;
    const int n1 = nk[ax1], n2 = nk[ax2];
    if (n1 < 2 || n2 < 2 || slice_idx < 0 || slice_idx >= nk[ax3])
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    double b_lat[9] = { 0 };
    if (wann_recip_lat(a_lat, b_lat, wc.eps) <= 0.0)
        return -1;

    const size_t u_str = 2 * (size_t)n_orb * (size_t)n_occ;
    const size_t m_str = 2 * (size_t)n_occ * (size_t)n_occ;
    const gdft_mark mk = gdft_arena_mark();
    double *w_mat = gdft_take(m_str * sizeof(double));
    double *w_tmp = gdft_take(m_str * sizeof(double));
    double *m_buf = gdft_take(m_str * sizeof(double));
    double *m_uni = gdft_take(m_str * sizeof(double));
    double *wcc = gdft_take((size_t)(n2 * n_occ) * sizeof(double));
    if (!w_mat || !w_tmp || !m_buf || !m_uni || !wcc) {
        gdft_arena_free(mk);
        return -1;
    }

    double b1[3] = { b_lat[3 * ax1] / n1, b_lat[3 * ax1 + 1] / n1, b_lat[3 * ax1 + 2] / n1 };

    for (int j = 0; j < n2; j++) {
        memset(w_mat, 0, m_str * sizeof(double));
        for (int n = 0; n < n_occ; n++)
            w_mat[2 * (n * n_occ + n)] = 1.0;

        for (int i = 0; i < n1; i++) {
            int idx1[3], idx2[3];
            idx1[ax1] = i; idx1[ax2] = j; idx1[ax3] = slice_idx;
            idx2[ax1] = (i + 1) % n1; idx2[ax2] = j; idx2[ax3] = slice_idx;
            const int k1 = wann_k_idx(idx1[0], idx1[1], idx1[2], nk);
            const int k2 = wann_k_idx(idx2[0], idx2[1], idx2[2], nk);
            double g1[3] = { 0, 0, 0 };
            if (i + 1 == n1)
                memcpy(g1, b_lat + 3 * ax1, 3 * sizeof(double));
            wann_link_m(n_orb, n_occ, u_z + (size_t)k1 * u_str, u_z + (size_t)k2 * u_str,
                NULL, b1, g1, orb_pos, gauge, wc.eps, m_buf);
            if (wann_zpolar(bl, n_occ, n_occ, m_buf, wc.eps, m_uni) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            wann_zgemm(n_occ, n_occ, n_occ, 0, 0, w_mat, m_uni, w_tmp);
            memcpy(w_mat, w_tmp, m_str * sizeof(double));
        }
        if (wann_unitary_phases(bl, n_occ, w_mat, wc.deg_tol, wcc + (size_t)j * (size_t)n_occ) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
    }

    if (wcc_out)
        memcpy(wcc_out, wcc, (size_t)(n2 * n_occ) * sizeof(double));

    /* Total Wilson-loop phase winding over full BZ [0, 2*pi). */
    double wind = 0.0, prev_phi = 0.0;
    for (int j = 0; j <= n2; j++) {
        const int jj = j % n2;
        double phi = 0.0;
        for (int n = 0; n < n_occ; n++)
            phi += wcc[jj * n_occ + n];
        phi = wann_wrap_pi(phi);
        if (j > 0)
            wind += wann_wrap_pi(phi - prev_phi);
        prev_phi = phi;
    }

    /* Soluyanov-Vanderbilt Z2 via largest-gap tracking over half-BZ [0, pi]. */
    const int n_half = n2 / 2;
    int parity = 0;
    double min_gap = _WANN_TWO_PI;
    double z_prev = 0.0;
    double g0 = wann_largest_gap(n_occ, wcc, &z_prev);
    if (g0 < min_gap)
        min_gap = g0;
    for (int j = 0; j < n_half; j++) {
        double z_cur = 0.0;
        const double gj = wann_largest_gap(n_occ, wcc + (size_t)(j + 1) * (size_t)n_occ, &z_cur);
        if (gj < min_gap)
            min_gap = gj;
        const double lo = (z_prev < z_cur) ? z_prev : z_cur;
        const double hi = (z_prev < z_cur) ? z_cur : z_prev;
        int n_cross = 0;
        for (int n = 0; n < n_occ; n++) {
            const double th = wcc[(j + 1) * n_occ + n];
            if (th > lo && th < hi)
                n_cross++;
        }
        parity ^= (n_cross & 1);
        z_prev = z_cur;
    }

    out->z2 = parity;
    out->winding = wind / _WANN_TWO_PI;
    out->max_gap = min_gap;
    gdft_arena_free(mk);
    return 0;
}

int gdft_wann_ahc(const gdft_blas *bl, const gdft_wann_cfg *cfg,
    const double a_lat[9], int nr, int n_wann,
    const int *r_int, const double *r_cart, const double *ham_r_z,
    const int nk_interp[3], double e_fermi, double temp_ha,
    gdft_wann_ahc_res *out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "ahc");
    if (!cfg || !a_lat || nr < 1 || n_wann < 1 || !r_int || !r_cart || !ham_r_z
        || !nk_interp || nk_interp[0] < 1 || nk_interp[1] < 1 || nk_interp[2] < 1 || !out)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    cfg = &wc;
    memset(out, 0, sizeof(*out));
    double b_lat[9] = { 0 };
    const double vol = wann_recip_lat(a_lat, b_lat, cfg->eps);
    if (vol <= 0.0)
        return -1;

    const int nk_tot = nk_interp[0] * nk_interp[1] * nk_interp[2];
    const int nth = (cfg->nthreads > 0) ? cfg->nthreads : 1;
    (void)nth;
    const size_t nw2 = 2 * (size_t)n_wann * (size_t)n_wann;
    const double eta2 = cfg->smear * cfg->smear;

    double om_sum[9] = { 0 };
    int fail = 0;

#ifdef _OPENMP
#pragma omp parallel num_threads(nth)
#endif
    {
        double loc[9] = { 0 };
        int lfail = 0;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int ik = 0; ik < nk_tot; ik++) {
            const int i0 = ik / (nk_interp[1] * nk_interp[2]);
            const int rem = ik % (nk_interp[1] * nk_interp[2]);
            const int i1 = rem / nk_interp[2];
            const int i2 = rem % nk_interp[2];
            const double kf[3] = {
                (double)i0 / nk_interp[0],
                (double)i1 / nk_interp[1],
                (double)i2 / nk_interp[2]
            };

            const gdft_mark mk = gdft_arena_mark();
            double *hk = gdft_take_zeros(nw2 * sizeof(double));
            double *dh = gdft_take_zeros(3 * nw2 * sizeof(double));
            double *vk = gdft_take(nw2 * sizeof(double));
            double *v_eig = gdft_take(3 * nw2 * sizeof(double));
            double *tmp = gdft_take(nw2 * sizeof(double));
            double *ew = gdft_take((size_t)n_wann * sizeof(double));
            double *occ = gdft_take((size_t)n_wann * sizeof(double));
            if (!hk || !dh || !vk || !v_eig || !tmp || !ew || !occ) {
                lfail = 1;
                gdft_arena_free(mk);
                continue;
            }

            for (int ir = 0; ir < nr; ir++) {
                const int *rv = r_int + 3 * ir;
                const double *rc = r_cart + 3 * ir;
                const double ph = _WANN_TWO_PI * (kf[0] * rv[0] + kf[1] * rv[1] + kf[2] * rv[2]);
                const double cp = cos(ph), sp = sin(ph);
                const double *hr = ham_r_z + (size_t)ir * nw2;
                for (int p = 0; p < n_wann * n_wann; p++) {
                    const double vr = hr[2 * p] * cp - hr[2 * p + 1] * sp;
                    const double vi = hr[2 * p] * sp + hr[2 * p + 1] * cp;
                    hk[2 * p] += vr;
                    hk[2 * p + 1] += vi;
                    /* i * R_a * exp(i k.R) * H(R) */
                    for (int a = 0; a < 3; a++) {
                        dh[(size_t)a * nw2 + 2 * p] += -rc[a] * vi;
                        dh[(size_t)a * nw2 + 2 * p + 1] += rc[a] * vr;
                    }
                }
            }
            if (gdft_zheev_z(bl, n_wann, hk, ew, vk, 1) != 0) {
                lfail = 1;
                gdft_arena_free(mk);
                continue;
            }
            for (int a = 0; a < 3; a++) {
                wann_zgemm(n_wann, n_wann, n_wann, 0, 0, dh + (size_t)a * nw2, vk, tmp);
                wann_zgemm(n_wann, n_wann, n_wann, 1, 0, vk, tmp, v_eig + (size_t)a * nw2);
            }
            for (int n = 0; n < n_wann; n++) {
                if (temp_ha > 0.0) {
                    const double x = (ew[n] - e_fermi) / temp_ha;
                    occ[n] = (x > 40.0) ? 0.0 : ((x < -40.0) ? 1.0 : 1.0 / (1.0 + exp(x)));
                } else {
                    occ[n] = (ew[n] < e_fermi) ? 1.0 : 0.0;
                }
            }
            for (int n = 0; n < n_wann; n++) {
                if (occ[n] < cfg->eps)
                    continue;
                for (int m = 0; m < n_wann; m++) {
                    if (m == n || occ[m] > 1.0 - cfg->eps)
                        continue;
                    const double ffac = occ[n] * (1.0 - occ[m]);
                    const double de = ew[m] - ew[n];
                    const double den = de * de + eta2;
                    if (den < 1e-28)
                        continue;
                    const double wgt = -2.0 * ffac / den;
                    for (int a = 0; a < 3; a++) {
                        const double var = v_eig[(size_t)a * nw2 + 2 * (n * n_wann + m)];
                        const double vai = v_eig[(size_t)a * nw2 + 2 * (n * n_wann + m) + 1];
                        for (int b = 0; b < 3; b++) {
                            const double vbr = v_eig[(size_t)b * nw2 + 2 * (m * n_wann + n)];
                            const double vbi = v_eig[(size_t)b * nw2 + 2 * (m * n_wann + n) + 1];
                            loc[3 * a + b] += wgt * (var * vbi + vai * vbr);
                        }
                    }
                }
            }
            gdft_arena_free(mk);
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        {
            for (int q = 0; q < 9; q++)
                om_sum[q] += loc[q];
            fail |= lfail;
        }
    }
    if (fail)
        return -2;

    const int is_2d = (nk_interp[2] == 1 && nk_interp[0] > 1 && nk_interp[1] > 1);
    double az_len = sqrt(dot3(a_lat + 6, a_lat + 6));
    if (az_len < cfg->eps)
        az_len = 1.0;

    for (int q = 0; q < 9; q++) {
        out->omega_int[q] = om_sum[q] / (double)nk_tot;
        /* sigma_3d = -1/(Nk * Vol) * sum_k Omega(k) in atomic units e^2 / (hbar * bohr). */
        const double sig_3d = -om_sum[q] / ((double)nk_tot * vol);
        out->sigma[q] = is_2d ? (sig_3d * az_len) : sig_3d;
        /* In units of e^2 / h = 1 / (2*pi) in atomic units: sigma_2d / (e^2/h) = 2*pi * sigma_2d. */
        out->sigma_e2h[q] = _WANN_TWO_PI * (sig_3d * az_len);
    }
    return 0;
}

/* Build supercell lattice vector list R_m with R_0 = (0, 0, 0) and partner table neg_m. */
static int wann_pbc_rgrid(const gdft_job *job, double *rvecs, int *neg_m) {
    const int n_tv = job->n_tv;
    const int lim[3] = {
        (n_tv >= 1) ? 1 : 0,
        (n_tv >= 2) ? 1 : 0,
        (n_tv >= 3) ? 1 : 0
    };
    int rint[27][3];
    int nr = 0;
    rint[nr][0] = 0; rint[nr][1] = 0; rint[nr][2] = 0;
    rvecs[0] = 0.0; rvecs[1] = 0.0; rvecs[2] = 0.0;
    nr++;
    for (int i0 = -lim[0]; i0 <= lim[0]; i0++) {
        for (int i1 = -lim[1]; i1 <= lim[1]; i1++) {
            for (int i2 = -lim[2]; i2 <= lim[2]; i2++) {
                if (i0 == 0 && i1 == 0 && i2 == 0)
                    continue;
                rint[nr][0] = i0; rint[nr][1] = i1; rint[nr][2] = i2;
                for (int c = 0; c < 3; c++)
                    rvecs[3 * nr + c] = i0 * job->tv[0 + c] + i1 * job->tv[3 + c] + i2 * job->tv[6 + c];
                nr++;
            }
        }
    }
    for (int m = 0; m < nr; m++) {
        neg_m[m] = m;
        for (int k = 0; k < nr; k++) {
            if (rint[k][0] == -rint[m][0] && rint[k][1] == -rint[m][1] && rint[k][2] == -rint[m][2]) {
                neg_m[m] = k;
                break;
            }
        }
    }
    return nr;
}

/* Solve generalized Hermitian eigenproblem F C = S C diag(w) via Lowdin S^{-1/2}. */
static int wann_zgeigh(const gdft_blas *bl, int n, const double *F, const double *S,
    double deg_tol, double *w, double *C) {
    const gdft_mark mk = gdft_arena_mark();
    const size_t n2 = 2 * (size_t)n * (size_t)n;
    double *Vs = gdft_take(n2 * sizeof(double));
    double *ws = gdft_take((size_t)n * sizeof(double));
    double *X = gdft_take(n2 * sizeof(double));
    double *T = gdft_take(n2 * sizeof(double));
    double *Fp = gdft_take(n2 * sizeof(double));
    double *Vf = gdft_take(n2 * sizeof(double));
    if (!Vs || !ws || !X || !T || !Fp || !Vf) {
        gdft_arena_free(mk);
        return -1;
    }
    if (gdft_zheev_z(bl, n, S, ws, Vs, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < n; k++) {
                const double sc = (ws[k] > deg_tol) ? (1.0 / sqrt(ws[k])) : 0.0;
                const double vir = Vs[2 * (i * n + k)], vii = Vs[2 * (i * n + k) + 1];
                const double vjr = Vs[2 * (j * n + k)], vji = -Vs[2 * (j * n + k) + 1];
                sr += sc * (vir * vjr - vii * vji);
                si += sc * (vir * vji + vii * vjr);
            }
            X[2 * (i * n + j)] = sr;
            X[2 * (i * n + j) + 1] = si;
        }
    }
    wann_zgemm(n, n, n, 0, 0, F, X, T);
    wann_zgemm(n, n, n, 1, 0, X, T, Fp);
    if (gdft_zheev_z(bl, n, Fp, w, Vf, 1) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    wann_zgemm(n, n, n, 0, 0, X, Vf, C);
    gdft_arena_free(mk);
    return 0;
}

/* Complete 3x3 lattice matrix from job->n_tv and job->tv (padding vacuum axes with 10 bohr). */
static void wann_job_lat(const gdft_job *job, double a_lat[9]) {
    memset(a_lat, 0, 9 * sizeof(double));
    for (int d = 0; d < job->n_tv && d < 3; d++)
        for (int c = 0; c < 3; c++)
            a_lat[3 * d + c] = job->tv[3 * d + c];
    if (job->n_tv == 1) {
        const double l0 = sqrt(dot3(a_lat, a_lat));
        double u[3] = { a_lat[0] / l0, a_lat[1] / l0, a_lat[2] / l0 };
        double ref[3] = { fabs(u[0]) < 0.9 ? 1.0 : 0.0, fabs(u[0]) < 0.9 ? 0.0 : 1.0, 0.0 };
        cross3(u, ref, a_lat + 3);
        const double l1 = sqrt(dot3(a_lat + 3, a_lat + 3));
        for (int c = 0; c < 3; c++)
            a_lat[3 + c] *= 10.0 / l1;
        cross3(u, a_lat + 3, a_lat + 6);
    } else if (job->n_tv == 2) {
        cross3(a_lat, a_lat + 3, a_lat + 6);
        const double l2 = sqrt(dot3(a_lat + 6, a_lat + 6));
        for (int c = 0; c < 3; c++)
            a_lat[6 + c] *= 10.0 / l2;
    }
}

/* Evaluate translationally invariant S(k, b) from real-space S(R) and dipole r(R). */
static void wann_build_skb(int nr, int n, const double *rvecs, const double *ao_ctr,
    const double *S_R, const double *r_R, const double k_cart[3], const double b_cart[3],
    double sv_tol, double *s_kb) {
    const size_t nn = (size_t)n * (size_t)n;
    memset(s_kb, 0, 2 * nn * sizeof(double));
    const double kb[3] = { k_cart[0] + b_cart[0], k_cart[1] + b_cart[1], k_cart[2] + b_cart[2] };
    for (int m = 0; m < nr; m++) {
        const double *rv = rvecs + 3 * m;
        const double kbr = dot3(kb, rv);
        const double *sm = S_R + (size_t)m * nn;
        const double *rx = r_R + ((size_t)0 * (size_t)nr + (size_t)m) * nn;
        const double *ry = r_R + ((size_t)1 * (size_t)nr + (size_t)m) * nn;
        const double *rz = r_R + ((size_t)2 * (size_t)nr + (size_t)m) * nn;
        for (int i = 0; i < n; i++) {
            const double *ci = ao_ctr + 3 * i;
            for (int j = 0; j < n; j++) {
                const double *cj = ao_ctr + 3 * j;
                const double rmid[3] = {
                    0.5 * (ci[0] + cj[0] + rv[0]),
                    0.5 * (ci[1] + cj[1] + rv[1]),
                    0.5 * (ci[2] + cj[2] + rv[2])
                };
                const double s_ij = sm[i * n + j];
                if (fabs(s_ij) > sv_tol) {
                    const double br = (b_cart[0] * rx[i * n + j]
                        + b_cart[1] * ry[i * n + j]
                        + b_cart[2] * rz[i * n + j]) / s_ij;
                    const double ph = kbr - br;
                    s_kb[2 * (i * n + j)] += cos(ph) * s_ij;
                    s_kb[2 * (i * n + j) + 1] += sin(ph) * s_ij;
                } else {
                    const double dr = b_cart[0] * (rx[i * n + j] - rmid[0] * s_ij)
                        + b_cart[1] * (ry[i * n + j] - rmid[1] * s_ij)
                        + b_cart[2] * (rz[i * n + j] - rmid[2] * s_ij);
                    const double ph = kbr - dot3(b_cart, rmid);
                    const double cp = cos(ph), sp = sin(ph);
                    s_kb[2 * (i * n + j)] += cp * s_ij + sp * dr;
                    s_kb[2 * (i * n + j) + 1] += sp * s_ij - cp * dr;
                }
            }
        }
    }
}

/* Evaluate exact real-space electronic dipole along non-periodic vacuum lattice axes (nk[ax] == 1). */
static void wann_pbc_vac_dipole(int nr, int n, int nocc, int nk_tot, const int nk[3],
    const double a_lat[9], const double b_lat[9], const double *rvecs, const double *r_R,
    const double *k_cart_all, const double *u_occ, double zero_tol, gdft_wann_pol_res *pol_out) {
    int has_vac = 0;
    for (int ax = 0; ax < 3; ax++)
        if (nk[ax] == 1)
            has_vac = 1;
    if (!has_vac)
        return;
    const size_t nn = (size_t)n * (size_t)n;
    const size_t uo_str = 2 * (size_t)n * (size_t)nocc;
    double dip_el[3] = { 0.0, 0.0, 0.0 };
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *uo = u_occ + (size_t)ik * uo_str;
        const double *kc = k_cart_all + 3 * ik;
        for (int m = 0; m < nr; m++) {
            const double ph = dot3(kc, rvecs + 3 * m);
            const double cp = cos(ph), sp = sin(ph);
            for (int c = 0; c < 3; c++) {
                const double *rm = r_R + ((size_t)c * (size_t)nr + (size_t)m) * nn;
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        const double rij = rm[i * n + j];
                        if (fabs(rij) < zero_tol)
                            continue;
                        double dr = 0.0, di = 0.0;
                        for (int o = 0; o < nocc; o++) {
                            const double uir = uo[2 * (i * nocc + o)], uii = -uo[2 * (i * nocc + o) + 1];
                            const double ujr = uo[2 * (j * nocc + o)], uji = uo[2 * (j * nocc + o) + 1];
                            dr += uir * ujr - uii * uji;
                            di += uir * uji + uii * ujr;
                        }
                        dip_el[c] += 2.0 * rij * (dr * cp - di * sp);
                    }
                }
            }
        }
    }
    const double inv_norm = -1.0 / ((double)nk_tot * pol_out->volume);
    const double p_vac[3] = { dip_el[0] * inv_norm, dip_el[1] * inv_norm, dip_el[2] * inv_norm };
    for (int ax = 0; ax < 3; ax++) {
        if (nk[ax] == 1) {
            const double s_ax = dot3(p_vac, b_lat + 3 * ax) / _WANN_TWO_PI;
            for (int c = 0; c < 3; c++)
                pol_out->pol_el[c] += s_ax * a_lat[3 * ax + c];
        }
    }
    const double ptot[3] = {
        pol_out->pol_el[0] + pol_out->pol_ion[0],
        pol_out->pol_el[1] + pol_out->pol_ion[1],
        pol_out->pol_el[2] + pol_out->pol_ion[2]
    };
    double frac[3] = { 0.0, 0.0, 0.0 };
    for (int ax = 0; ax < 3; ax++) {
        const double q = dot3(ptot, b_lat + 3 * ax) * (pol_out->volume / (2.0 * _WANN_TWO_PI));
        frac[ax] = (nk[ax] > 1) ? (q - round(q)) : q;
    }
    for (int c = 0; c < 3; c++) {
        pol_out->pol_tot[c] = 0.0;
        for (int ax = 0; ax < 3; ax++)
            pol_out->pol_tot[c] += frac[ax] * pol_out->pol_quant[3 * ax + c];
    }
}

/* Build real-space S(R), F(R), dipole r(R), and AO centers via supercell SCF on job. */
static int wann_pbc_supercell_mats(const gdft_job *job, int nr, const double *rvecs, const int *neg_m,
    int nth, int *n_out, int *nocc_out, double **S_R_out, double **F_R_out,
    double **r_R_out, double **ao_ctr_out) {
    const int natm = job->natm;
    const gdft_mark tmk = gdft_arena_mark();
    int *z_sup = gdft_take((size_t)(nr * natm) * sizeof(int));
    double *xyz_sup = gdft_take((size_t)(3 * nr * natm) * sizeof(double));
    if (!z_sup || !xyz_sup) {
        gdft_arena_free(tmk);
        return -1;
    }
    for (int m = 0; m < nr; m++) {
        for (int a = 0; a < natm; a++) {
            z_sup[m * natm + a] = job->z[a];
            for (int c = 0; c < 3; c++)
                xyz_sup[3 * (m * natm + a) + c] = job->xyz[3 * a + c] + rvecs[3 * m + c];
        }
    }

    gdft_job j_sup = *job;
    j_sup.natm = nr * natm;
    j_sup.z = z_sup;
    j_sup.xyz = xyz_sup;
    j_sup.charge = nr * job->charge;
    j_sup.mult = 1;
    j_sup.n_tv = 0;
    j_sup.nthreads = nth;

    gdft_mol msup;
    memset(&msup, 0, sizeof(msup));
    if (gdft_mol_init(&msup, &j_sup) != 0) {
        gdft_arena_free(tmk);
        return -2;
    }
    const int n = (int)(msup.nao / nr);
    const int nsup = (int)msup.nao;
    const int nocc = (int)(msup.nocc / nr);
    *n_out = n;
    *nocc_out = nocc;

    gdft_grid grid;
    memset(&grid, 0, sizeof(grid));
    const int is_dft = (j_sup.func && j_sup.func->level >= 0);
    if (is_dft)
        gdft_grid_init_job(&grid, &msup, &j_sup, j_sup.func->level > 0, nth);

    gdft_wfn wfn;
    memset(&wfn, 0, sizeof(wfn));
    gdft_res sres;
    memset(&sres, 0, sizeof(sres));
    double mark_t = now_sec();
    const int scf_rc = gdft_scf_run(&wfn, &j_sup, &msup, is_dft ? &grid : NULL, NULL, 0, &sres, &mark_t);
    if (scf_rc != 0 || !wfn.C || !wfn.eps) {
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(tmk);
        return -3;
    }

    const size_t ns2 = (size_t)nsup * (size_t)nsup;
    const size_t nn = (size_t)n * (size_t)n;
    double *S_R = gdft_take_zeros((size_t)nr * nn * sizeof(double));
    double *F_R = gdft_take_zeros((size_t)nr * nn * sizeof(double));
    double *r_R = gdft_take_zeros(3 * (size_t)nr * nn * sizeof(double));
    double *ao_ctr = gdft_take((size_t)(3 * n) * sizeof(double));
    const gdft_mark smk = gdft_arena_mark();
    double *S_sup = gdft_take_zeros(ns2 * sizeof(double));
    double *F_sup = gdft_take_zeros(ns2 * sizeof(double));
    double *R_sup = gdft_take_zeros(3 * ns2 * sizeof(double));
    double *T_sup = gdft_take(ns2 * sizeof(double));
    double *SC = gdft_take((size_t)nsup * (size_t)wfn.nmo * sizeof(double));
    if (!S_R || !F_R || !r_R || !ao_ctr || !S_sup || !F_sup || !R_sup || !T_sup || !SC) {
        gdft_arena_free(smk);
        gdft_wfn_free(&wfn, &j_sup);
        if (is_dft)
            gdft_grid_free(&grid);
        gdft_mol_free(&msup);
        gdft_arena_free(tmk);
        return -1;
    }

    const int64_t sh[2] = { 0, msup.nbas };
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    gdft_int_mat(ci->ovlp, 0, gdft_query_work(ci->ovlp, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
        S_sup, msup.ao_offs, sh, sh, 0, 1, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
    if (ci->r) {
        gdft_int_mat(ci->r, 0, gdft_query_work(ci->r, 2, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env),
            R_sup, msup.ao_offs, sh, sh, 0, 3, nsup, nsup, msup.atm, msup.natm, msup.bas, msup.nbas, msup.env, nth);
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nsup, wfn.nmo, nsup, 1.0, S_sup, nsup, wfn.C, wfn.nmo, 0.0, SC, wfn.nmo);
    for (int64_t i = 0; i < nsup; i++)
        for (int64_t k = 0; k < wfn.nmo; k++)
            T_sup[i * wfn.nmo + k] = SC[i * wfn.nmo + k] * wfn.eps[k];
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nsup, nsup, wfn.nmo, 1.0, T_sup, wfn.nmo, SC, wfn.nmo, 0.0, F_sup, nsup);

    for (int64_t s = 0; s < msup.nbas; s++) {
        const int a = (int)msup.sh_atm[s];
        if (a >= natm)
            continue;
        const int64_t i0 = msup.ao_offs[s], i1 = msup.ao_offs[s + 1];
        for (int64_t i = i0; i < i1 && i < n; i++)
            for (int c = 0; c < 3; c++)
                ao_ctr[3 * i + c] = job->xyz[3 * a + c];
    }
    for (int m = 0; m < nr; m++) {
        const int nm = neg_m[m];
        for (int i = 0; i < n; i++) {
            for (int j = 0; j < n; j++) {
                S_R[(size_t)m * nn + i * n + j] = 0.5 * (S_sup[i * nsup + m * n + j] + S_sup[j * nsup + nm * n + i]);
                F_R[(size_t)m * nn + i * n + j] = 0.5 * (F_sup[i * nsup + m * n + j] + F_sup[j * nsup + nm * n + i]);
                for (int c = 0; c < 3; c++)
                    r_R[((size_t)c * (size_t)nr + (size_t)m) * nn + i * n + j] = R_sup[(size_t)c * ns2 + i * nsup + m * n + j];
            }
        }
    }

    gdft_arena_free(smk);
    gdft_wfn_free(&wfn, &j_sup);
    if (is_dft)
        gdft_grid_free(&grid);
    gdft_mol_free(&msup);
    *S_R_out = S_R;
    *F_R_out = F_R;
    *r_R_out = r_R;
    *ao_ctr_out = ao_ctr;
    return 0;
}

int gdft_wann_pbc_bloch(const gdft_job *job, const gdft_wann_cfg *cfg, const int nk[3], int nb,
    const double *b_cart, const int *nn_k,
    int *nao_out, int *nocc_out, double *eig_out, double *u_out,
    double *m_kb_out, gdft_wann_pol_res *pol_out) {
    GDFT_SPAN_STAGE(_sp, "wannier", "pbc_bloch");
    if (!job || job->n_tv < 1 || job->n_tv > 3 || !job->bl || !job->ci || !job->ci->ovlp
        || !nk || nk[0] < 1 || nk[1] < 1 || nk[2] < 1)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    const int nth = (job->nthreads > 0) ? job->nthreads : 1;
    const int natm = job->natm;
    const gdft_mark mk = gdft_arena_mark();

    double rvecs[27 * 3] = { 0 };
    int neg_m[27] = { 0 };
    const int nr = wann_pbc_rgrid(job, rvecs, neg_m);

    int n = 0, nocc = 0;
    double *S_R = NULL, *F_R = NULL, *r_R = NULL, *ao_ctr = NULL;
    const int mat_rc = wann_pbc_supercell_mats(job, nr, rvecs, neg_m, nth, &n, &nocc, &S_R, &F_R, &r_R, &ao_ctr);
    if (mat_rc != 0) {
        gdft_arena_free(mk);
        return mat_rc;
    }
    if (nao_out)
        *nao_out = n;
    if (nocc_out)
        *nocc_out = nocc;

    double a_lat[9], b_lat[9];
    wann_job_lat(job, a_lat);
    wann_recip_lat(a_lat, b_lat, wc.eps);

    const int nk_tot = nk[0] * nk[1] * nk[2];
    const size_t nn = (size_t)n * (size_t)n;
    const size_t n2 = 2 * nn;
    double *u_all = gdft_take((size_t)nk_tot * n2 * sizeof(double));
    double *e_all = gdft_take((size_t)nk_tot * (size_t)n * sizeof(double));
    double *Fk = gdft_take(n2 * sizeof(double));
    double *Sk = gdft_take(n2 * sizeof(double));
    double *k_cart_all = gdft_take((size_t)(3 * nk_tot) * sizeof(double));
    if (!u_all || !e_all || !Fk || !Sk || !k_cart_all) {
        gdft_arena_free(mk);
        return -1;
    }

    for (int i0 = 0; i0 < nk[0]; i0++) {
        for (int i1 = 0; i1 < nk[1]; i1++) {
            for (int i2 = 0; i2 < nk[2]; i2++) {
                const int ik = wann_k_idx(i0, i1, i2, nk);
                double kc[3] = { 0.0, 0.0, 0.0 };
                const double f[3] = { (double)i0 / nk[0], (double)i1 / nk[1], (double)i2 / nk[2] };
                for (int d = 0; d < 3; d++)
                    for (int c = 0; c < 3; c++)
                        kc[c] += f[d] * b_lat[3 * d + c];
                memcpy(k_cart_all + 3 * ik, kc, 3 * sizeof(double));
                memset(Fk, 0, n2 * sizeof(double));
                memset(Sk, 0, n2 * sizeof(double));
                for (int m = 0; m < nr; m++) {
                    const double ph = dot3(kc, rvecs + 3 * m);
                    const double cp = cos(ph), sp = sin(ph);
                    const double *fm = F_R + (size_t)m * nn;
                    const double *sm = S_R + (size_t)m * nn;
                    for (size_t p = 0; p < nn; p++) {
                        Fk[2 * p] += fm[p] * cp;
                        Fk[2 * p + 1] += fm[p] * sp;
                        Sk[2 * p] += sm[p] * cp;
                        Sk[2 * p + 1] += sm[p] * sp;
                    }
                }
                if (wann_zgeigh(job->bl, n, Fk, Sk, wc.deg_tol, e_all + (size_t)ik * (size_t)n, u_all + (size_t)ik * n2) != 0) {
                    gdft_arena_free(mk);
                    return -4;
                }
            }
        }
    }

    if (eig_out)
        memcpy(eig_out, e_all, (size_t)nk_tot * (size_t)n * sizeof(double));
    if (u_out)
        memcpy(u_out, u_all, (size_t)nk_tot * n2 * sizeof(double));

    const size_t uo_str = 2 * (size_t)n * (size_t)nocc;
    double *u_occ = gdft_take((size_t)nk_tot * uo_str * sizeof(double));
    double *s_kb = gdft_take(n2 * sizeof(double));
    if (!u_occ || !s_kb) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int ik = 0; ik < nk_tot; ik++) {
        const double *uk = u_all + (size_t)ik * n2;
        double *uo = u_occ + (size_t)ik * uo_str;
        for (int i = 0; i < n; i++)
            for (int m = 0; m < nocc; m++) {
                uo[2 * (i * nocc + m)] = uk[2 * (i * n + m)];
                uo[2 * (i * nocc + m) + 1] = uk[2 * (i * n + m) + 1];
            }
    }

    if (m_kb_out && nb > 0 && b_cart && nn_k) {
        const size_t mo2 = 2 * (size_t)nocc * (size_t)nocc;
        for (int ik = 0; ik < nk_tot; ik++) {
            for (int ib = 0; ib < nb; ib++) {
                const int jk = nn_k[ik * nb + ib];
                wann_build_skb(nr, n, rvecs, ao_ctr, S_R, r_R, k_cart_all + 3 * ik, b_cart + 3 * ib,
                    wc.shell_sv_tol, s_kb);
                wann_pair_ovlp(n, nocc, u_occ + (size_t)ik * uo_str, u_occ + (size_t)jk * uo_str,
                    s_kb, NULL, NULL, wc.eps, m_kb_out + ((size_t)ik * (size_t)nb + (size_t)ib) * mo2);
            }
        }
    }

    if (pol_out) {
        double *s_step = gdft_take(3 * (size_t)nk_tot * n2 * sizeof(double));
        double *z_ion = gdft_take((size_t)natm * sizeof(double));
        if (!s_step || !z_ion) {
            gdft_arena_free(mk);
            return -1;
        }
        for (int a = 0; a < natm; a++)
            z_ion[a] = (double)job->z[a];
        for (int ax = 0; ax < 3; ax++) {
            double bs[3] = { b_lat[3 * ax] / nk[ax], b_lat[3 * ax + 1] / nk[ax], b_lat[3 * ax + 2] / nk[ax] };
            for (int ik = 0; ik < nk_tot; ik++) {
                wann_build_skb(nr, n, rvecs, ao_ctr, S_R, r_R, k_cart_all + 3 * ik, bs,
                    wc.shell_sv_tol, s_step + ((size_t)ax * (size_t)nk_tot + (size_t)ik) * n2);
            }
        }
        gdft_wann_berry_pol(&wc, a_lat, nk, n, nocc, u_occ, s_step, NULL, GDFT_WANN_GAUGE_LATTICE,
            2.0, natm, z_ion, job->xyz, pol_out);
        wann_pbc_vac_dipole(nr, n, nocc, nk_tot, nk, a_lat, b_lat, rvecs, r_R, k_cart_all, u_occ,
            wc.zero_tol, pol_out);
    }

    gdft_arena_free(mk);
    return 0;
}

/* Unwrap polarization difference dP = P_plus - P_minus to minimal image modulo polarization quantum. */
static void wann_unwrap_dpol(const double a_lat[9], const int nk[3], double vol, double gs,
    double eps, const double p_plus[3], const double p_minus[3], double dp[3]) {
    double b_lat[9] = { 0 };
    wann_recip_lat(a_lat, b_lat, eps);
    double raw[3] = { p_plus[0] - p_minus[0], p_plus[1] - p_minus[1], p_plus[2] - p_minus[2] };
    double frac[3] = { 0.0, 0.0, 0.0 };
    for (int ax = 0; ax < 3; ax++) {
        const double q = dot3(raw, b_lat + 3 * ax) * (vol / (gs * _WANN_TWO_PI));
        frac[ax] = (nk[ax] > 1) ? (q - round(q)) : q;
    }
    for (int c = 0; c < 3; c++) {
        dp[c] = 0.0;
        for (int ax = 0; ax < 3; ax++)
            dp[c] += frac[ax] * (gs / vol) * a_lat[3 * ax + c];
    }
}

int gdft_wann_pbc_born(const gdft_job *job, const gdft_wann_cfg *cfg,
    const int nk[3], double *z_born) {
    GDFT_SPAN_STAGE(_sp, "wannier", "pbc_born");
    if (!job || !cfg || !nk || !z_born || job->natm < 1 || cfg->fd_disp <= 0.0)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    cfg = &wc;
    const int natm = job->natm;
    const double dh = cfg->fd_disp;
    const gdft_mark mk = gdft_arena_mark();
    double *xyz_p = gdft_take((size_t)(3 * natm) * sizeof(double));
    if (!xyz_p) {
        gdft_arena_free(mk);
        return -1;
    }
    double a_lat[9];
    wann_job_lat(job, a_lat);

    for (int a = 0; a < natm; a++) {
        for (int beta = 0; beta < 3; beta++) {
            gdft_wann_pol_res pp, pm;
            gdft_job jp = *job;
            jp.xyz = xyz_p;
            jp.nthreads = (cfg->nthreads > 0) ? cfg->nthreads : job->nthreads;

            memcpy(xyz_p, job->xyz, (size_t)(3 * natm) * sizeof(double));
            xyz_p[3 * a + beta] += dh;
            if (gdft_wann_pbc_bloch(&jp, cfg, nk, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &pp) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            memcpy(xyz_p, job->xyz, (size_t)(3 * natm) * sizeof(double));
            xyz_p[3 * a + beta] -= dh;
            if (gdft_wann_pbc_bloch(&jp, cfg, nk, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &pm) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            double dp[3];
            wann_unwrap_dpol(a_lat, nk, pp.volume, 2.0, cfg->eps, pp.pol_tot, pm.pol_tot, dp);
            for (int alpha = 0; alpha < 3; alpha++)
                z_born[(a * 3 + alpha) * 3 + beta] = pp.volume * dp[alpha] / (2.0 * dh);
        }
    }
    gdft_arena_free(mk);
    return 0;
}

int gdft_wann_pbc_piezo(const gdft_job *job, const gdft_wann_cfg *cfg,
    const int nk[3], double *piezo) {
    GDFT_SPAN_STAGE(_sp, "wannier", "pbc_piezo");
    if (!job || !cfg || !nk || !piezo || job->natm < 1 || cfg->fd_strain <= 0.0)
        return -1;
    const gdft_wann_cfg wc = wann_resolve_cfg(cfg);
    cfg = &wc;
    static const int voigt_a[6] = { 0, 1, 2, 1, 0, 0 };
    static const int voigt_b[6] = { 0, 1, 2, 2, 2, 1 };
    const int natm = job->natm;
    const double ds = cfg->fd_strain;
    const gdft_mark mk = gdft_arena_mark();
    double *xyz_s = gdft_take((size_t)(3 * natm) * sizeof(double));
    if (!xyz_s) {
        gdft_arena_free(mk);
        return -1;
    }
    double a_lat[9];
    wann_job_lat(job, a_lat);

    for (int v = 0; v < 6; v++) {
        const int al = voigt_a[v], be = voigt_b[v];
        gdft_wann_pol_res pp, pm;
        for (int sgn = 0; sgn < 2; sgn++) {
            const double eps = (sgn == 0) ? ds : -ds;
            double D[3][3] = { { 1.0, 0.0, 0.0 }, { 0.0, 1.0, 0.0 }, { 0.0, 0.0, 1.0 } };
            if (al == be) {
                D[al][al] += eps;
            } else {
                D[al][be] += 0.5 * eps;
                D[be][al] += 0.5 * eps;
            }
            gdft_job js = *job;
            js.xyz = xyz_s;
            js.nthreads = (cfg->nthreads > 0) ? cfg->nthreads : job->nthreads;
            memset(js.tv, 0, sizeof(js.tv));
            for (int d = 0; d < job->n_tv && d < 3; d++)
                for (int i = 0; i < 3; i++)
                    for (int j = 0; j < 3; j++)
                        js.tv[3 * d + i] += D[i][j] * job->tv[3 * d + j];
            for (int a = 0; a < natm; a++)
                for (int i = 0; i < 3; i++) {
                    double val = 0.0;
                    for (int j = 0; j < 3; j++)
                        val += D[i][j] * job->xyz[3 * a + j];
                    xyz_s[3 * a + i] = val;
                }
            if (gdft_wann_pbc_bloch(&js, cfg, nk, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                    sgn == 0 ? &pp : &pm) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
        }
        double dp[3];
        wann_unwrap_dpol(a_lat, nk, 0.5 * (pp.volume + pm.volume), 2.0, cfg->eps, pp.pol_tot, pm.pol_tot, dp);
        for (int alpha = 0; alpha < 3; alpha++)
            piezo[alpha * 6 + v] = dp[alpha] / (2.0 * ds);
    }
    gdft_arena_free(mk);
    return 0;
}
