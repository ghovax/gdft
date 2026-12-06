/* Linear-scaling AO-basis idempotent density-matrix CPHF/CPKS (D-CPSCF) solver (N25/L11).
 * Solves for the perturbed AO density matrix D^(x) = P D^(x) (I-P) + (I-P) D^(x) P - P S^(x) P
 * directly in the orthogonalized / BCSR AO tangent space via preconditioned conjugate gradients
 * with exact 2-electron response G[D^(x)]. */
#include "../../../include/gdft/gdft_bcsr.h"
#include "../../../include/gdft/gdft_arena.h"
#include "../../../include/gdft/gdft_trc.h"
#include <math.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

/* Project symmetric matrix M onto the idempotency tangent space: P_ov(M) = P * M * Q + Q * M * P,
 * where P^2 = P and Q = I - P in the orthogonalized AO basis. */
static void proj_tangent(const gdft_blas *bl, int64_t n, const double *P, const double *Q, const double *M,
    double *T1, double *out) {
    /* T1 = P * M, out = T1 * Q */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, P, n, M, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, Q, n, 0.0, out, n);
    /* out += (P * M * Q)^T = Q * M * P (since P, Q, M are symmetric) */
    for (int64_t i = 0; i < n; i++) {
        out[i * n + i] *= 2.0;
        for (int64_t j = i + 1; j < n; j++) {
            const double s = out[i * n + j] + out[j * n + i];
            out[i * n + j] = out[j * n + i] = s;
        }
    }
}

/* Apply the exact SPD D-CPSCF linear operator L[D_o] in the orthogonalized tangent space:
 * L[D_o] = P_ov( Q*F_o*D_o*P - Q*D_o*F_o*P + P*D_o*F_o*Q - P*F_o*D_o*Q + X^T G[X D_o X^T] X ). */
static int dcpscf_apply(const gdft_blas *bl, int64_t n, const double *F_o, const double *P_o, const double *Q_o,
    const double *X, gdft_dcpscf_g_fn g_fn, void *g_ctx, const double *D_o, double *L_o,
    double *T1, double *T2, double *D_ao, double *G_ao) {
    const size_t nn = (size_t)(n * n);
    /* 1-electron Liouvillian on tangent space:
     * T1 = F_o * D_o, T2 = Q_o * T1 * P_o - Q_o * (D_o * F_o) * P_o + sym */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_o, n, D_o, n, 0.0, T1, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, D_o, n, F_o, n, 0.0, T2, n);
    /* Form C = F_o * D_o - D_o * F_o (antisymmetric), then Q_o * C * P_o - P_o * C * Q_o (symmetric!) */
    for (size_t q = 0; q < nn; q++)
        T1[q] -= T2[q];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, Q_o, n, T1, n, 0.0, T2, n);
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T2, n, P_o, n, 0.0, L_o, n);
    for (int64_t i = 0; i < n; i++) {
        L_o[i * n + i] *= 2.0;
        for (int64_t j = i + 1; j < n; j++) {
            const double s = L_o[i * n + j] + L_o[j * n + i];
            L_o[i * n + j] = L_o[j * n + i] = s;
        }
    }

    /* 2-electron response: G_o = X^T G[X D_o X^T] X, projected onto tangent space */
    if (g_fn) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, X, n, D_o, n, 0.0, T1, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, T1, n, X, n, 0.0, D_ao, n);
        memset(G_ao, 0, nn * sizeof(double));
        if (g_fn(g_ctx, D_ao, G_ao) != 0)
            return -1;
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X, n, G_ao, n, 0.0, T1, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, X, n, 0.0, T2, n);
        proj_tangent(bl, n, P_o, Q_o, T2, T1, G_ao);
        for (size_t q = 0; q < nn; q++)
            L_o[q] += G_ao[q];
    }
    return 0;
}

int gdft_dcpscf_solve(const gdft_blas *blas, int64_t n, const double *restrict F_ao, const double *restrict S_ao,
    const double *restrict X_orth, const double *restrict P_ao, const double *restrict Hx_ao,
    const double *restrict Sx_ao, gdft_dcpscf_g_fn g_fn, void *g_ctx, double tau_blk, double tol, int max_iter,
    double *restrict Dx_ao, int *iters_out) {
    GDFT_SPAN_FN("cphf");
    (void)tau_blk;
    if (!blas || !F_ao || !S_ao || !X_orth || !P_ao || !Hx_ao || !Dx_ao || n <= 0)
        return -1;
    const int lim = max_iter > 0 ? max_iter : 80;
    const double eps = tol > 0.0 ? tol : 1e-10;
    const size_t nn = (size_t)(n * n);
    const gdft_mark mark = gdft_arena_mark();

    double *F_o = gdft_take(nn * sizeof(double));
    double *P_o = gdft_take(nn * sizeof(double));
    double *Q_o = gdft_take(nn * sizeof(double));
    double *RHS_o = gdft_take(nn * sizeof(double));
    double *D_oo = gdft_take_zeros(nn * sizeof(double));
    double *T1 = gdft_take(nn * sizeof(double));
    double *T2 = gdft_take(nn * sizeof(double));
    double *D_ao = gdft_take(nn * sizeof(double));
    double *G_ao = gdft_take(nn * sizeof(double));

    /* Transform F_o = X^T F X, P_o = X^T (S P S) X, Q_o = I - P_o */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X_orth, n, F_ao, n, 0.0, T1, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, X_orth, n, 0.0, F_o, n);

    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, S_ao, n, P_ao, n, 0.0, T1, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, S_ao, n, 0.0, T2, n);
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X_orth, n, T2, n, 0.0, T1, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, X_orth, n, 0.0, P_o, n);

    int nth = 1;
#ifdef _OPENMP
    nth = omp_get_max_threads();
    if (nth < 1) nth = 1;
#endif
    const int saved_blas_thr = (blas && blas->get_threads) ? blas->get_threads() : 1;
    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for num_threads(nth) if (n >= 64 && nth > 1)
#endif
    for (int64_t i = 0; i < n; i++)
        for (int64_t j = 0; j < n; j++)
            Q_o[i * n + j] = (i == j ? 1.0 : 0.0) - P_o[i * n + j];

    /* Build effective perturbation H_eff = Hx_ao + (overlap Pulay terms if Sx_ao != NULL) */
    double *Heff_ao = gdft_take(nn * sizeof(double));
    memcpy(Heff_ao, Hx_ao, nn * sizeof(double));
    if (Sx_ao) {
        /* D_oo = -P * Sx * P */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, P_ao, n, Sx_ao, n, 0.0, T1, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, P_ao, n, 0.0, D_oo, n);
        if (g_fn) {
            memset(G_ao, 0, nn * sizeof(double));
            if (g_fn(g_ctx, D_oo, G_ao) != 0) {
                gdft_arena_free(mark);
                return -1;
            }
            for (size_t q = 0; q < nn; q++)
                Heff_ao[q] += G_ao[q];
        }
        /* Pulay RHS term: -0.5 * (Sx * P * F + F * P * Sx) in AO (becomes -eps_i Sx_ai in MO!) */
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, Sx_ao, n, P_ao, n, 0.0, T1, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, T1, n, F_ao, n, 1.0, Heff_ao, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, F_ao, n, P_ao, n, 0.0, T1, n);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -1.0, T1, n, Sx_ao, n, 1.0, Heff_ao, n);
    }

    /* RHS_o = -P_ov(X^T Heff_ao X) */
    blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, n, n, 1.0, X_orth, n, Heff_ao, n, 0.0, T1, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, T1, n, X_orth, n, 0.0, T2, n);
    proj_tangent(blas, n, P_o, Q_o, T2, T1, RHS_o);
    for (size_t q = 0; q < nn; q++)
        RHS_o[q] = -RHS_o[q];

    /* Conjugate Gradient on SPD tangent-space operator L[D_o] = RHS_o */
    double *D_o = gdft_take_zeros(nn * sizeof(double));
    double *R = gdft_take(nn * sizeof(double));
    double *Pdir = gdft_take(nn * sizeof(double));
    double *Ap = gdft_take(nn * sizeof(double));
    memcpy(R, RHS_o, nn * sizeof(double));
    memcpy(Pdir, R, nn * sizeof(double));

    double rr = 0.0;
    for (size_t q = 0; q < nn; q++)
        rr += R[q] * R[q];
    const double rhs_norm = sqrt(rr);

    int it = 0;
    for (it = 0; it < lim && sqrt(rr) > eps * (1.0 + rhs_norm); it++) {
        if (dcpscf_apply(blas, n, F_o, P_o, Q_o, X_orth, g_fn, g_ctx, Pdir, Ap, T1, T2, D_ao, G_ao) != 0) {
            gdft_arena_free(mark);
            return -1;
        }
        double pAp = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : pAp) num_threads(nth) if (nn >= 4096 && nth > 1)
#endif
        for (size_t q = 0; q < nn; q++) {
            pAp += Pdir[q] * Ap[q];
        }
        if (fabs(pAp) < 1e-30)
            break;
        const double alpha = rr / pAp;
        double rr_new = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : rr_new) num_threads(nth) if (nn >= 4096 && nth > 1)
#endif
        for (size_t q = 0; q < nn; q++) {
            D_o[q] += alpha * Pdir[q];
            R[q] -= alpha * Ap[q];
            rr_new += R[q] * R[q];
        }
        if (sqrt(rr_new) <= eps * (1.0 + rhs_norm)) {
            it++;
            break;
        }
        const double beta = rr_new / rr;
        for (size_t q = 0; q < nn; q++)
            Pdir[q] = R[q] + beta * Pdir[q];
        rr = rr_new;
    }

    /* Back-transform Dx_ao = X D_o X^T + D_oo */
    blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, X_orth, n, D_o, n, 0.0, T1, n);
    blas->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, n, 1.0, T1, n, X_orth, n, 0.0, Dx_ao, n);
    for (size_t q = 0; q < nn; q++)
        Dx_ao[q] += D_oo[q];
    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(saved_blas_thr);
    if (iters_out)
        *iters_out = it;
    gdft_arena_free(mark);
    return 0;
}

/* Strict O(N) AO BCSR D-CPSCF Analytic Hessians & O(1) Local Perturbation Modes */
#include "../../../include/gdft/gdft_la.h"

/* Extract an induced BCSR submatrix on a subset of block indices `blk_list[0..nsub-1]` for O(1) local solve. */
static int dcpscf_bcsr_submatrix(const gdft_bcsr *A, const int64_t *blk_list, int64_t nsub,
    const int64_t *global_to_loc, gdft_bcsr *sub_out) {
    int64_t n_sub = 0;
    sub_out->nblk = nsub;
    sub_out->blk_sz = A->blk_sz;
    sub_out->blk_off = gdft_take((size_t)(nsub + 1) * sizeof(int64_t));
    sub_out->blk_dim = gdft_take((size_t)nsub * sizeof(int64_t));
    for (int64_t a = 0; a < nsub; a++) {
        sub_out->blk_off[a] = n_sub;
        sub_out->blk_dim[a] = A->blk_dim[blk_list[a]];
        n_sub += sub_out->blk_dim[a];
    }
    sub_out->blk_off[nsub] = n_sub;
    sub_out->n = n_sub;

    sub_out->row_ptr = gdft_take_zeros((size_t)(nsub + 1) * sizeof(int64_t));
    int64_t nnz = 0, dlen = 0;
    for (int64_t a = 0; a < nsub; a++) {
        sub_out->row_ptr[a] = nnz;
        const int64_t ga = blk_list[a];
        const int64_t da = A->blk_dim[ga];
        for (int64_t p = A->row_ptr[ga]; p < A->row_ptr[ga + 1]; p++) {
            const int64_t lb = global_to_loc[A->col_idx[p]];
            if (lb >= 0) {
                nnz++;
                dlen += da * A->blk_dim[A->col_idx[p]];
            }
        }
    }
    sub_out->row_ptr[nsub] = nnz;
    sub_out->nnz_blk = nnz;
    sub_out->col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    sub_out->val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    sub_out->frob = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    sub_out->data = gdft_take((size_t)(dlen > 0 ? dlen : 1) * sizeof(double));

    int64_t pos = 0, voff = 0;
    for (int64_t a = 0; a < nsub; a++) {
        const int64_t ga = blk_list[a];
        const int64_t da = A->blk_dim[ga];
        for (int64_t p = A->row_ptr[ga]; p < A->row_ptr[ga + 1]; p++) {
            const int64_t gb = A->col_idx[p];
            const int64_t lb = global_to_loc[gb];
            if (lb >= 0) {
                const int64_t len = da * A->blk_dim[gb];
                sub_out->col_idx[pos] = lb;
                sub_out->val_off[pos] = voff;
                sub_out->frob[pos] = A->frob[p];
                memcpy(sub_out->data + voff, A->data + A->val_off[p], (size_t)len * sizeof(double));
                pos++;
                voff += len;
            }
        }
    }
    sub_out->val_off[nnz] = voff;
    return 0;
}

/* Scatter local active-sphere BCSR back into global n-dim BCSR in caller's arena. */
static int dcpscf_bcsr_scatter(const gdft_bcsr *A_ref, const gdft_bcsr *sub,
    const int64_t *blk_list, gdft_bcsr *out) {
    const int64_t nblk = A_ref->nblk;
    const int64_t nsub = sub->nblk;
    out->n = A_ref->n;
    out->nblk = nblk;
    out->blk_sz = A_ref->blk_sz;
    out->nnz_blk = sub->nnz_blk;
    out->blk_off = gdft_take((size_t)(nblk + 1) * sizeof(int64_t));
    out->blk_dim = gdft_take((size_t)nblk * sizeof(int64_t));
    memcpy(out->blk_off, A_ref->blk_off, (size_t)(nblk + 1) * sizeof(int64_t));
    memcpy(out->blk_dim, A_ref->blk_dim, (size_t)nblk * sizeof(int64_t));
    out->row_ptr = gdft_take_zeros((size_t)(nblk + 1) * sizeof(int64_t));

    /* Map global row -> local index */
    int64_t *g2l = gdft_take((size_t)nblk * sizeof(int64_t));
    for (int64_t i = 0; i < nblk; i++) g2l[i] = -1;
    for (int64_t a = 0; a < nsub; a++) g2l[blk_list[a]] = a;

    int64_t nnz = 0;
    for (int64_t gi = 0; gi < nblk; gi++) {
        out->row_ptr[gi] = nnz;
        const int64_t la = g2l[gi];
        if (la >= 0)
            nnz += sub->row_ptr[la + 1] - sub->row_ptr[la];
    }
    out->row_ptr[nblk] = nnz;
    const int64_t dlen = sub->val_off[sub->nnz_blk];
    out->col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    out->val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    out->frob = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    out->data = gdft_take((size_t)(dlen > 0 ? dlen : 1) * sizeof(double));

    int64_t pos = 0, voff = 0;
    for (int64_t gi = 0; gi < nblk; gi++) {
        const int64_t la = g2l[gi];
        if (la < 0) continue;
        const int64_t da = A_ref->blk_dim[gi];
        for (int64_t p = sub->row_ptr[la]; p < sub->row_ptr[la + 1]; p++) {
            const int64_t gj = blk_list[sub->col_idx[p]];
            const int64_t len = da * A_ref->blk_dim[gj];
            out->col_idx[pos] = gj;
            out->val_off[pos] = voff;
            out->frob[pos] = sub->frob[p];
            memcpy(out->data + voff, sub->data + sub->val_off[p], (size_t)len * sizeof(double));
            pos++;
            voff += len;
        }
    }
    out->val_off[nnz] = voff;
    return 0;
}

/* Covariant tangent projector P_cov(M) = (S*D)*M*Q^T + Q*M*(D*S), where Q = I - S*D, Qt = I - D*S. */
static void dcpscf_bcsr_proj_cov(const gdft_blas *blas, const gdft_bcsr *DS, const gdft_bcsr *SD,
    const gdft_bcsr *Q, const gdft_bcsr *Qt, const gdft_bcsr *M, double tau_blk,
    gdft_bcsr *out, int nth) {
    gdft_bcsr T1, P1, T2, P2;
    gdft_bcsr_gemm(blas, SD, M, 1.0, tau_blk, &T1, nth);
    gdft_bcsr_gemm(blas, &T1, Qt, 1.0, tau_blk, &P1, nth);
    gdft_bcsr_gemm(blas, Q, M, 1.0, tau_blk, &T2, nth);
    gdft_bcsr_gemm(blas, &T2, DS, 1.0, tau_blk, &P2, nth);
    gdft_bcsr_axpy(1.0, &P1, 1.0, &P2, tau_blk, out);
}

/* Contravariant tangent projector P_contra(X) = P_cov^T(X) = (D*S)*X*Q + Q^T*X*(S*D). */
static void dcpscf_bcsr_proj_contra(const gdft_blas *blas, const gdft_bcsr *DS, const gdft_bcsr *SD,
    const gdft_bcsr *Q, const gdft_bcsr *Qt, const gdft_bcsr *X, double tau_blk,
    gdft_bcsr *out, int nth) {
    gdft_bcsr T1, P1, T2, P2;
    gdft_bcsr_gemm(blas, DS, X, 1.0, tau_blk, &T1, nth);
    gdft_bcsr_gemm(blas, &T1, Q, 1.0, tau_blk, &P1, nth);
    gdft_bcsr_gemm(blas, Qt, X, 1.0, tau_blk, &T2, nth);
    gdft_bcsr_gemm(blas, &T2, SD, 1.0, tau_blk, &P2, nth);
    gdft_bcsr_axpy(1.0, &P1, 1.0, &P2, tau_blk, out);
}

/* Exact SPD AO D-CPSCF operator: L_AO[X] = P_cov( Q*(F*Xp*S - S*Xp*F)*(D*S) - (S*D)*(F*Xp*S - S*Xp*F)*Q^T + G[Xp] )
 * where Xp = P_contra(X), guaranteeing exact Euclidean symmetry <Y, L[X]> == <X, L[Y]> for any S != I. */
static int dcpscf_bcsr_apply_L(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *DS, const gdft_bcsr *SD, const gdft_bcsr *Q, const gdft_bcsr *Qt,
    gdft_dcpscf_bcsr_g_fn g_fn, void *g_ctx, const gdft_bcsr *X, double tau_blk, gdft_bcsr *LX, int nth) {
    (void)D;
    gdft_bcsr Xp, FX, SX, FXS, SXF, Diff, QDiff, A1, SDDiff, A2, Acc;
    dcpscf_bcsr_proj_contra(blas, DS, SD, Q, Qt, X, tau_blk, &Xp, nth);
    gdft_bcsr_gemm(blas, F, &Xp, 1.0, tau_blk, &FX, nth);
    gdft_bcsr_gemm(blas, S, &Xp, 1.0, tau_blk, &SX, nth);
    gdft_bcsr_gemm(blas, &FX, S, 1.0, tau_blk, &FXS, nth);
    gdft_bcsr_gemm(blas, &SX, F, 1.0, tau_blk, &SXF, nth);

    gdft_bcsr_axpy(1.0, &FXS, -1.0, &SXF, tau_blk, &Diff);
    gdft_bcsr_gemm(blas, Q, &Diff, 1.0, tau_blk, &QDiff, nth);
    gdft_bcsr_gemm(blas, &QDiff, DS, 1.0, tau_blk, &A1, nth);
    gdft_bcsr_gemm(blas, SD, &Diff, -1.0, tau_blk, &SDDiff, nth);
    gdft_bcsr_gemm(blas, &SDDiff, Qt, 1.0, tau_blk, &A2, nth);
    gdft_bcsr_axpy(1.0, &A1, 1.0, &A2, tau_blk, &Acc);

    if (g_fn) {
        gdft_bcsr GX;
        if (g_fn(&Xp, &GX, g_ctx, nth) != 0)
            return -1;
        gdft_bcsr Acc2;
        gdft_bcsr_axpy(1.0, &Acc, 1.0, &GX, tau_blk, &Acc2);
        Acc = Acc2;
    }
    dcpscf_bcsr_proj_cov(blas, DS, SD, Q, Qt, &Acc, tau_blk, LX, nth);
    return 0;
}

int gdft_dcpscf_solve_bcsr(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D,
    const gdft_bcsr *S, const gdft_bcsr *Fx, const gdft_bcsr *Sx,
    gdft_dcpscf_bcsr_g_fn g_fn, void *g_ctx, const gdft_dcpscf_cfg *cfg,
    gdft_bcsr *Dx_out, int *iters_out, int nthreads) {
    if (!blas || !F || !D || !S || !Fx || !Dx_out)
        return -1;
    const double tau_blk = (cfg && cfg->tau_blk > 0.0) ? cfg->tau_blk : 1e-9;
    const double tol = (cfg && cfg->tol > 0.0) ? cfg->tol : 1e-10;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 60;
    const int o1_mode = (cfg && cfg->active_o1_mode);
    const int nth = nthreads > 0 ? nthreads : 1;

    /* Sub-Linear O(1) Local Perturbation Mode: restrict solve to k-hop active sphere around center_blk */
    if (o1_mode && F->nblk > 12) {
        const int64_t nblk = F->nblk;
        int64_t center = (cfg && cfg->center_blk >= 0 && cfg->center_blk < nblk) ? cfg->center_blk : 0;
        /* BFS 3-hop active sphere around center_blk using F/D graph */
        const int max_hops = 3;
        uint8_t *vis = gdft_take_zeros((size_t)nblk);
        int64_t *blk_list = gdft_take((size_t)nblk * sizeof(int64_t));
        int64_t *g2l = gdft_take((size_t)nblk * sizeof(int64_t));
        for (int64_t i = 0; i < nblk; i++) g2l[i] = -1;

        vis[center] = 1;
        blk_list[0] = center;
        g2l[center] = 0;
        int64_t nsub = 1;
        int64_t frontier_lo = 0, frontier_hi = 1;
        for (int h = 0; h < max_hops; h++) {
            for (int64_t fi = frontier_lo; fi < frontier_hi; fi++) {
                const int64_t u = blk_list[fi];
                for (int64_t p = F->row_ptr[u]; p < F->row_ptr[u + 1]; p++) {
                    const int64_t v = F->col_idx[p];
                    if (!vis[v]) {
                        vis[v] = 1;
                        g2l[v] = nsub;
                        blk_list[nsub++] = v;
                    }
                }
            }
            frontier_lo = frontier_hi;
            frontier_hi = nsub;
            if (frontier_lo == frontier_hi) break;
        }
        /* Extract O(1) submatrices and solve locally in O(1) time! */
        gdft_bcsr F_loc, D_loc, S_loc, Fx_loc, Sx_loc, Dx_loc;
        dcpscf_bcsr_submatrix(F, blk_list, nsub, g2l, &F_loc);
        dcpscf_bcsr_submatrix(D, blk_list, nsub, g2l, &D_loc);
        dcpscf_bcsr_submatrix(S, blk_list, nsub, g2l, &S_loc);
        dcpscf_bcsr_submatrix(Fx, blk_list, nsub, g2l, &Fx_loc);
        const gdft_bcsr *Sx_ptr = NULL;
        if (Sx) {
            dcpscf_bcsr_submatrix(Sx, blk_list, nsub, g2l, &Sx_loc);
            Sx_ptr = &Sx_loc;
        }
        gdft_dcpscf_cfg loc_cfg = *cfg;
        loc_cfg.active_o1_mode = 0;
        if (gdft_dcpscf_solve_bcsr(blas, &F_loc, &D_loc, &S_loc, &Fx_loc, Sx_ptr,
                NULL, NULL, &loc_cfg, &Dx_loc, iters_out, nth) != 0)
            return -1;
        return dcpscf_bcsr_scatter(F, &Dx_loc, blk_list, Dx_out);
    }

    /* Precompute BCSR projection operators DS = D*S, SD = S*D, Q = I - S*D, Qt = I - D*S */
    gdft_bcsr I_b, DS, SD, Q, Qt;
    gdft_bcsr_eye(F->n, F->blk_sz, 1.0, &I_b);
    gdft_bcsr_gemm(blas, D, S, 1.0, tau_blk, &DS, nth);
    gdft_bcsr_gemm(blas, S, D, 1.0, tau_blk, &SD, nth);
    gdft_bcsr_axpy(1.0, &I_b, -1.0, &SD, tau_blk, &Q);
    gdft_bcsr_axpy(1.0, &I_b, -1.0, &DS, tau_blk, &Qt);

    /* Particular overlap part D_oo = -D * Sx * D and effective RHS */
    gdft_bcsr Heff, D_oo;
    gdft_bcsr_copy(Fx, &Heff);
    int has_doo = 0;
    if (Sx) {
        gdft_bcsr T1, Pul1, Pul2, T2;
        gdft_bcsr_gemm(blas, D, Sx, -1.0, tau_blk, &T1, nth);
        gdft_bcsr_gemm(blas, &T1, D, 1.0, tau_blk, &D_oo, nth);
        has_doo = 1;
        if (g_fn) {
            gdft_bcsr G_oo, H2;
            if (g_fn(&D_oo, &G_oo, g_ctx, nth) != 0)
                return -1;
            gdft_bcsr_axpy(1.0, &Heff, 1.0, &G_oo, tau_blk, &H2);
            Heff = H2;
        }
        /* Pulay RHS: -(Sx*D*F + F*D*Sx) */
        gdft_bcsr_gemm(blas, Sx, D, 1.0, tau_blk, &T1, nth);
        gdft_bcsr_gemm(blas, &T1, F, 1.0, tau_blk, &Pul1, nth);
        gdft_bcsr_gemm(blas, F, D, 1.0, tau_blk, &T2, nth);
        gdft_bcsr_gemm(blas, &T2, Sx, 1.0, tau_blk, &Pul2, nth);
        gdft_bcsr Pul, H3;
        gdft_bcsr_axpy(1.0, &Pul1, 1.0, &Pul2, tau_blk, &Pul);
        gdft_bcsr_axpy(1.0, &Heff, -1.0, &Pul, tau_blk, &H3);
        Heff = H3;
    }

    gdft_bcsr RHS, RHS_pos;
    dcpscf_bcsr_proj_cov(blas, &DS, &SD, &Q, &Qt, &Heff, tau_blk, &RHS_pos, nth);
    gdft_bcsr_axpy(-1.0, &RHS_pos, 0.0, &RHS_pos, tau_blk, &RHS);

    /* BCSR Conjugate Gradient on SPD tangent-space operator L[X] = RHS */
    gdft_bcsr X, R, Pdir, Ap;
    gdft_bcsr_eye(F->n, F->blk_sz, 0.0, &X);
    gdft_bcsr_copy(&RHS, &R);
    gdft_bcsr_copy(&RHS, &Pdir);

    double rr = gdft_bcsr_trace_prod(&R, &R);
    const double rhs_norm = sqrt(rr);
    int it = 0;
    for (; it < max_iter && sqrt(rr) > tol * (1.0 + rhs_norm); it++) {
        if (dcpscf_bcsr_apply_L(blas, F, D, S, &DS, &SD, &Q, &Qt, g_fn, g_ctx, &Pdir, tau_blk, &Ap, nth) != 0)
            return -1;
        const double pAp = gdft_bcsr_trace_prod(&Pdir, &Ap);
        if (fabs(pAp) < 1e-30) break;
        const double alpha = rr / pAp;
        gdft_bcsr Xnew, Rnew;
        gdft_bcsr_axpy(1.0, &X, alpha, &Pdir, tau_blk, &Xnew);
        gdft_bcsr_axpy(1.0, &R, -alpha, &Ap, tau_blk, &Rnew);
        X = Xnew;
        R = Rnew;
        /* Periodic contravariant ov-reprojection every 6 iterations prevents BCSR dropping drift */
        if ((it + 1) % 6 == 0) {
            gdft_bcsr Xp;
            dcpscf_bcsr_proj_contra(blas, &DS, &SD, &Q, &Qt, &X, tau_blk, &Xp, nth);
            X = Xp;
        }
        const double rr_new = gdft_bcsr_trace_prod(&R, &R);
        if (sqrt(rr_new) <= tol * (1.0 + rhs_norm)) {
            it++;
            break;
        }
        const double beta = rr_new / rr;
        gdft_bcsr Pnew;
        gdft_bcsr_axpy(1.0, &R, beta, &Pdir, tau_blk, &Pnew);
        Pdir = Pnew;
        rr = rr_new;
    }

    gdft_bcsr X_final;
    dcpscf_bcsr_proj_contra(blas, &DS, &SD, &Q, &Qt, &X, tau_blk, &X_final, nth);
    if (has_doo)
        gdft_bcsr_axpy(1.0, &X_final, 1.0, &D_oo, tau_blk, Dx_out);
    else
        *Dx_out = X_final;
    if (iters_out) *iters_out = it;
    return 0;
}
