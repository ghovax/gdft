/* Arena-backed Block-Compressed Sparse Row (BCSR) linear algebra engine. */
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
static inline int _bcsr_tid(void) { return omp_get_thread_num(); }
#else
static inline int _bcsr_tid(void) { return 0; }
#endif
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <string.h>

static void bcsr_make_part(int64_t n, int64_t blk_sz, int64_t *nblk_out, int64_t **off_out, int64_t **dim_out) {
    const int64_t bs = blk_sz > 0 ? blk_sz : 16;
    const int64_t nb = (n + bs - 1) / bs;
    int64_t *off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *dim = gdft_take((size_t)nb * sizeof(int64_t));
    for (int64_t b = 0; b < nb; b++) {
        off[b] = b * bs;
        dim[b] = (b + 1) * bs <= n ? bs : (n - b * bs);
    }
    off[nb] = n;
    *nblk_out = nb;
    *off_out = off;
    *dim_out = dim;
}

static double blk_frob(const double *p, int64_t cnt) {
    double s = 0.0;
    for (int64_t i = 0; i < cnt; i++)
        s += p[i] * p[i];
    return sqrt(s);
}

int gdft_bcsr_from_dense(int64_t n, int64_t blk_sz, const double *restrict A, double tau_blk, gdft_bcsr *out) {
    GDFT_SPAN_FN("bcsr");
    if (!A || !out || n <= 0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->n = n;
    out->blk_sz = blk_sz > 0 ? blk_sz : 16;
    bcsr_make_part(n, out->blk_sz, &out->nblk, &out->blk_off, &out->blk_dim);
    const int64_t nb = out->nblk;
    out->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t nnz = 0, total_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        out->row_ptr[bi] = nnz;
        const int64_t r0 = out->blk_off[bi], rm = out->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            const int64_t c0 = out->blk_off[bj], cm = out->blk_dim[bj];
            double s2 = 0.0;
            for (int64_t r = 0; r < rm; r++) {
                const double *ar = A + (r0 + r) * n + c0;
                for (int64_t c = 0; c < cm; c++)
                    s2 += ar[c] * ar[c];
            }
            if (sqrt(s2) >= tau_blk) {
                nnz++;
                total_vals += rm * cm;
            }
        }
    }
    out->row_ptr[nb] = nnz;
    out->nnz_blk = nnz;
    out->col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    out->val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    out->frob = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    out->data = gdft_take((size_t)(total_vals > 0 ? total_vals : 1) * sizeof(double));
    int64_t idx = 0, voff = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t r0 = out->blk_off[bi], rm = out->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            const int64_t c0 = out->blk_off[bj], cm = out->blk_dim[bj];
            double s2 = 0.0;
            for (int64_t r = 0; r < rm; r++) {
                const double *ar = A + (r0 + r) * n + c0;
                for (int64_t c = 0; c < cm; c++)
                    s2 += ar[c] * ar[c];
            }
            const double fn = sqrt(s2);
            if (fn >= tau_blk) {
                out->col_idx[idx] = bj;
                out->val_off[idx] = voff;
                out->frob[idx] = fn;
                double *dst = out->data + voff;
                for (int64_t r = 0; r < rm; r++)
                    memcpy(dst + r * cm, A + (r0 + r) * n + c0, (size_t)cm * sizeof(double));
                voff += rm * cm;
                idx++;
            }
        }
    }
    out->val_off[nnz] = voff;
    return 0;
}

int gdft_bcsr_to_dense(const gdft_bcsr *A, double *restrict out) {
    if (!A || !out || A->n <= 0)
        return -1;
    const int64_t n = A->n;
    memset(out, 0, (size_t)(n * n) * sizeof(double));
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t r0 = A->blk_off[bi], rm = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t c0 = A->blk_off[bj], cm = A->blk_dim[bj];
            const double *src = A->data + A->val_off[p];
            for (int64_t r = 0; r < rm; r++)
                memcpy(out + (r0 + r) * n + c0, src + r * cm, (size_t)cm * sizeof(double));
        }
    }
    return 0;
}

int gdft_bcsr_eye(int64_t n, int64_t blk_sz, double scale, gdft_bcsr *out) {
    if (!out || n <= 0)
        return -1;
    memset(out, 0, sizeof(*out));
    out->n = n;
    out->blk_sz = blk_sz > 0 ? blk_sz : 16;
    bcsr_make_part(n, out->blk_sz, &out->nblk, &out->blk_off, &out->blk_dim);
    const int64_t nb = out->nblk;
    out->nnz_blk = nb;
    out->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    out->col_idx = gdft_take((size_t)nb * sizeof(int64_t));
    out->val_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    out->frob = gdft_take((size_t)nb * sizeof(double));
    int64_t total_vals = 0;
    for (int64_t b = 0; b < nb; b++)
        total_vals += out->blk_dim[b] * out->blk_dim[b];
    out->data = gdft_take_zeros((size_t)total_vals * sizeof(double));
    int64_t voff = 0;
    for (int64_t b = 0; b < nb; b++) {
        const int64_t d = out->blk_dim[b];
        out->row_ptr[b] = b;
        out->col_idx[b] = b;
        out->val_off[b] = voff;
        out->frob[b] = fabs(scale) * sqrt((double)d);
        double *dst = out->data + voff;
        for (int64_t i = 0; i < d; i++)
            dst[i * d + i] = scale;
        voff += d * d;
    }
    out->row_ptr[nb] = nb;
    out->val_off[nb] = voff;
    return 0;
}

int gdft_bcsr_copy(const gdft_bcsr *A, gdft_bcsr *out) {
    if (!A || !out || A->n <= 0)
        return -1;
    *out = *A;
    const int64_t nb = A->nblk, nnz = A->nnz_blk, tv = A->val_off[nnz];
    out->blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    out->blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    out->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    out->col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    out->val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    out->frob = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    out->data = gdft_take((size_t)(tv > 0 ? tv : 1) * sizeof(double));
    memcpy(out->blk_off, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(out->blk_dim, A->blk_dim, (size_t)nb * sizeof(int64_t));
    memcpy(out->row_ptr, A->row_ptr, (size_t)(nb + 1) * sizeof(int64_t));
    if (nnz > 0) {
        memcpy(out->col_idx, A->col_idx, (size_t)nnz * sizeof(int64_t));
        memcpy(out->frob, A->frob, (size_t)nnz * sizeof(double));
    }
    memcpy(out->val_off, A->val_off, (size_t)(nnz + 1) * sizeof(int64_t));
    if (tv > 0)
        memcpy(out->data, A->data, (size_t)tv * sizeof(double));
    return 0;
}

int gdft_bcsr_transpose(const gdft_bcsr *A, gdft_bcsr *At) {
    if (!A || !At || A->n <= 0)
        return -1;
    const int64_t nb = A->nblk, nnz = A->nnz_blk, tv = A->val_off[nnz];
    *At = *A;
    At->blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    At->blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    At->row_ptr = gdft_take_zeros((size_t)(nb + 1) * sizeof(int64_t));
    At->col_idx = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    At->val_off = gdft_take((size_t)(nnz + 1) * sizeof(int64_t));
    At->frob = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(double));
    At->data = gdft_take((size_t)(tv > 0 ? tv : 1) * sizeof(double));
    memcpy(At->blk_off, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(At->blk_dim, A->blk_dim, (size_t)nb * sizeof(int64_t));
    for (int64_t p = 0; p < nnz; p++)
        At->row_ptr[A->col_idx[p] + 1]++;
    for (int64_t b = 0; b < nb; b++)
        At->row_ptr[b + 1] += At->row_ptr[b];
    const gdft_mark m = gdft_arena_mark();
    int64_t *cur = gdft_take((size_t)nb * sizeof(int64_t));
    memcpy(cur, At->row_ptr, (size_t)nb * sizeof(int64_t));
    int64_t *src_map = gdft_take((size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t));
    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t q = cur[bj]++;
            At->col_idx[q] = bi;
            At->frob[q] = A->frob[p];
            src_map[q] = p;
        }
    }
    int64_t voff = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = At->blk_dim[bi];
        for (int64_t q = At->row_ptr[bi]; q < At->row_ptr[bi + 1]; q++) {
            const int64_t bj = At->col_idx[q];
            const int64_t cm = At->blk_dim[bj];
            const double *src = A->data + A->val_off[src_map[q]];
            double *dst = At->data + voff;
            At->val_off[q] = voff;
            for (int64_t r = 0; r < rm; r++)
                for (int64_t c = 0; c < cm; c++)
                    dst[r * cm + c] = src[c * rm + r];
            voff += rm * cm;
        }
    }
    At->val_off[nnz] = voff;
    gdft_arena_free(m);
    return 0;
}

int gdft_bcsr_axpy(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B, double tau_blk, gdft_bcsr *C) {
    if (!A || !B || !C || A->n != B->n || A->nblk != B->nblk)
        return -1;
    const int64_t nb = A->nblk;
    memset(C, 0, sizeof(*C));
    C->n = A->n;
    C->nblk = nb;
    C->blk_sz = A->blk_sz;
    C->blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    C->blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    C->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    memcpy(C->blk_off, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(C->blk_dim, A->blk_dim, (size_t)nb * sizeof(int64_t));

    /* Upper bound on nnz blocks is A->nnz_blk + B->nnz_blk */
    const int64_t max_nnz = A->nnz_blk + B->nnz_blk;
    const int64_t max_vals = A->val_off[A->nnz_blk] + B->val_off[B->nnz_blk];
    C->col_idx = gdft_take((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(int64_t));
    C->val_off = gdft_take((size_t)(max_nnz + 1) * sizeof(int64_t));
    C->frob = gdft_take((size_t)(max_nnz > 0 ? max_nnz : 1) * sizeof(double));
    C->data = gdft_take((size_t)(max_vals > 0 ? max_vals : 1) * sizeof(double));

    int64_t idx = 0, voff = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C->row_ptr[bi] = idx;
        const int64_t rm = C->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea || pb < eb) {
            const int64_t ca = pa < ea ? A->col_idx[pa] : nb + 1;
            const int64_t cb = pb < eb ? B->col_idx[pb] : nb + 1;
            const int64_t bj = ca < cb ? ca : cb;
            const int64_t cm = C->blk_dim[bj];
            const int64_t cnt = rm * cm;
            double *dst = C->data + voff;
            if (ca == cb) {
                const double *sa = A->data + A->val_off[pa];
                const double *sb = B->data + B->val_off[pb];
                for (int64_t k = 0; k < cnt; k++)
                    dst[k] = alpha * sa[k] + beta * sb[k];
                pa++;
                pb++;
            } else if (ca < cb) {
                const double *sa = A->data + A->val_off[pa];
                for (int64_t k = 0; k < cnt; k++)
                    dst[k] = alpha * sa[k];
                pa++;
            } else {
                const double *sb = B->data + B->val_off[pb];
                for (int64_t k = 0; k < cnt; k++)
                    dst[k] = beta * sb[k];
                pb++;
            }
            const double fn = blk_frob(dst, cnt);
            if (fn >= tau_blk) {
                C->col_idx[idx] = bj;
                C->val_off[idx] = voff;
                C->frob[idx] = fn;
                voff += cnt;
                idx++;
            }
        }
    }
    C->row_ptr[nb] = idx;
    C->val_off[idx] = voff;
    C->nnz_blk = idx;
    return 0;
}

int gdft_bcsr_gemm(const gdft_blas *blas, const gdft_bcsr *A, const gdft_bcsr *B, double alpha, double tau_blk,
    gdft_bcsr *C, int nthreads) {
    GDFT_SPAN_FN("bcsr");
    if (!blas || !A || !B || !C || A->n != B->n || A->nblk != B->nblk)
        return -1;
    const int64_t nb = A->nblk, bs = A->blk_sz;
    const double abs_a = fabs(alpha);
    memset(C, 0, sizeof(*C));
    C->n = A->n;
    C->nblk = nb;
    C->blk_sz = bs;
    C->blk_off = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    C->blk_dim = gdft_take((size_t)nb * sizeof(int64_t));
    C->row_ptr = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    memcpy(C->blk_off, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(C->blk_dim, A->blk_dim, (size_t)nb * sizeof(int64_t));

    /* Symbolic pass: count surviving output blocks per row using Cauchy-Schwarz Frobenius screening */
    const gdft_mark m_sym = gdft_arena_mark();
    int64_t *row_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    int64_t *row_vals = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    const int nt = nthreads > 1 ? nthreads : 1;
    const int use_nt = (nb >= 8 && nt > 1) ? nt : 1;

    /* Per-thread scratch for symbolic marker + numeric dense row accumulation */
    int64_t *t_mark = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    for (int64_t i = 0; i < (int64_t)use_nt * nb; i++)
        t_mark[i] = -1;

    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt) if(use_nt > 1)
    for (int64_t bi = 0; bi < nb; bi++) {
        const int tid = _bcsr_tid();
        int64_t *mk = t_mark + (int64_t)tid * nb;
        const int64_t rm = A->blk_dim[bi];
        int64_t cnt = 0, vcnt = 0;
        for (int64_t pa = A->row_ptr[bi]; pa < A->row_ptr[bi + 1]; pa++) {
            const int64_t bk = A->col_idx[pa];
            const double fa = abs_a * A->frob[pa];
            if (fa == 0.0)
                continue;
            for (int64_t pb = B->row_ptr[bk]; pb < B->row_ptr[bk + 1]; pb++) {
                if (fa * B->frob[pb] < tau_blk)
                    continue;
                const int64_t bj = B->col_idx[pb];
                if (mk[bj] != bi) {
                    mk[bj] = bi;
                    cnt++;
                    vcnt += rm * B->blk_dim[bj];
                }
            }
        }
        row_cnt[bi] = cnt;
        row_vals[bi] = vcnt;
    }

    int64_t total_nnz = 0, total_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C->row_ptr[bi] = total_nnz;
        total_nnz += row_cnt[bi];
        total_vals += row_vals[bi];
    }
    C->row_ptr[nb] = total_nnz;
    C->nnz_blk = total_nnz;

    /* Allocate upper-bound output buffers before releasing symbolic scratch */
    int64_t *row_ptr_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *row_voff_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    memcpy(row_ptr_ub, C->row_ptr, (size_t)(nb + 1) * sizeof(int64_t));
    int64_t vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        row_voff_ub[bi] = vo;
        vo += row_vals[bi];
    }
    row_voff_ub[nb] = vo;

    int64_t *tmp_col = gdft_take((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int64_t));
    double *tmp_frob = gdft_take((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(double));
    double *tmp_data = gdft_take((size_t)(total_vals > 0 ? total_vals : 1) * sizeof(double));
    int64_t *actual_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));

    /* Per-thread row accumulator buffer (nb * bs * bs doubles) + col list */
    double *t_acc = gdft_take((size_t)use_nt * (size_t)nb * (size_t)(bs * bs) * sizeof(double));
    int64_t *t_cols = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    for (int64_t i = 0; i < (int64_t)use_nt * nb; i++)
        t_mark[i] = -1;

    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (use_nt > 1 && blas->set_threads)
        blas->set_threads(1);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt) if(use_nt > 1)
    for (int64_t bi = 0; bi < nb; bi++) {
        const int tid = _bcsr_tid();
        int64_t *mk = t_mark + (int64_t)tid * nb;
        int64_t *cols = t_cols + (int64_t)tid * nb;
        double *acc = t_acc + (int64_t)tid * nb * (bs * bs);
        const int64_t rm = A->blk_dim[bi];
        int64_t nactive = 0;
        for (int64_t pa = A->row_ptr[bi]; pa < A->row_ptr[bi + 1]; pa++) {
            const int64_t bk = A->col_idx[pa];
            const int64_t km = A->blk_dim[bk];
            const double fa = abs_a * A->frob[pa];
            if (fa == 0.0)
                continue;
            const double *Ab = A->data + A->val_off[pa];
            for (int64_t pb = B->row_ptr[bk]; pb < B->row_ptr[bk + 1]; pb++) {
                if (fa * B->frob[pb] < tau_blk)
                    continue;
                const int64_t bj = B->col_idx[pb];
                const int64_t cm = B->blk_dim[bj];
                double *Cb = acc + bj * (bs * bs);
                double beta_c = 1.0;
                if (mk[bj] != bi) {
                    mk[bj] = bi;
                    cols[nactive++] = bj;
                    beta_c = 0.0;
                }
                const double *Bb = B->data + B->val_off[pb];
                blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, rm, cm, km, alpha, Ab, km, Bb, cm, beta_c, Cb, cm);
            }
        }
        /* Insertion sort active columns so CSR row is strictly column-sorted */
        for (int64_t i = 1; i < nactive; i++) {
            const int64_t key = cols[i];
            int64_t j = i - 1;
            while (j >= 0 && cols[j] > key) {
                cols[j + 1] = cols[j];
                j--;
            }
            cols[j + 1] = key;
        }
        int64_t w = row_ptr_ub[bi];
        int64_t dv = row_voff_ub[bi];
        int64_t kept = 0;
        for (int64_t i = 0; i < nactive; i++) {
            const int64_t bj = cols[i];
            const int64_t cm = B->blk_dim[bj];
            const double *Cb = acc + bj * (bs * bs);
            const double fn = blk_frob(Cb, rm * cm);
            if (fn >= tau_blk) {
                tmp_col[w + kept] = bj;
                tmp_frob[w + kept] = fn;
                memcpy(tmp_data + dv, Cb, (size_t)(rm * cm) * sizeof(double));
                dv += rm * cm;
                kept++;
            }
        }
        actual_cnt[bi] = kept;
    }

    if (use_nt > 1 && blas->set_threads)
        blas->set_threads(prev_bt);

    /* Compact surviving blocks into final C arrays */
    int64_t fin_nnz = 0, fin_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        fin_nnz += actual_cnt[bi];
        const int64_t rm = A->blk_dim[bi];
        const int64_t w = row_ptr_ub[bi];
        for (int64_t k = 0; k < actual_cnt[bi]; k++)
            fin_vals += rm * B->blk_dim[tmp_col[w + k]];
    }
    int64_t *fin_col = gdft_take((size_t)(fin_nnz > 0 ? fin_nnz : 1) * sizeof(int64_t));
    int64_t *fin_voff = gdft_take((size_t)(fin_nnz + 1) * sizeof(int64_t));
    double *fin_frob = gdft_take((size_t)(fin_nnz > 0 ? fin_nnz : 1) * sizeof(double));
    double *fin_data = gdft_take((size_t)(fin_vals > 0 ? fin_vals : 1) * sizeof(double));

    int64_t dst_idx = 0, dst_v = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C->row_ptr[bi] = dst_idx;
        const int64_t rm = A->blk_dim[bi];
        const int64_t w = row_ptr_ub[bi];
        int64_t src_v = row_voff_ub[bi];
        for (int64_t k = 0; k < actual_cnt[bi]; k++) {
            const int64_t bj = tmp_col[w + k];
            const int64_t cm = B->blk_dim[bj];
            fin_col[dst_idx] = bj;
            fin_frob[dst_idx] = tmp_frob[w + k];
            fin_voff[dst_idx] = dst_v;
            memcpy(fin_data + dst_v, tmp_data + src_v, (size_t)(rm * cm) * sizeof(double));
            src_v += rm * cm;
            dst_v += rm * cm;
            dst_idx++;
        }
    }
    C->row_ptr[nb] = dst_idx;
    fin_voff[dst_idx] = dst_v;
    C->nnz_blk = dst_idx;
    C->col_idx = fin_col;
    C->val_off = fin_voff;
    C->frob = fin_frob;
    C->data = fin_data;
    (void)m_sym;
    return 0;
}

int gdft_bcsr_commutator(const gdft_blas *blas, const gdft_bcsr *F, const gdft_bcsr *D, const gdft_bcsr *S,
    double tau_blk, gdft_bcsr *E, int nthreads) {
    if (!blas || !F || !D || !S || !E)
        return -1;
    gdft_bcsr FD, FDS, FDS_t;
    if (gdft_bcsr_gemm(blas, F, D, 1.0, tau_blk, &FD, nthreads) != 0)
        return -1;
    if (gdft_bcsr_gemm(blas, &FD, S, 1.0, tau_blk, &FDS, nthreads) != 0)
        return -1;
    /* For symmetric F, D, S: (F D S)^T = S D F */
    if (gdft_bcsr_transpose(&FDS, &FDS_t) != 0)
        return -1;
    return gdft_bcsr_axpy(1.0, &FDS, -1.0, &FDS_t, tau_blk, E);
}

double gdft_bcsr_trace(const gdft_bcsr *A) {
    if (!A)
        return 0.0;
    double tr = 0.0;
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t d = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            if (A->col_idx[p] == bi) {
                const double *blk = A->data + A->val_off[p];
                for (int64_t i = 0; i < d; i++)
                    tr += blk[i * d + i];
                break;
            }
        }
    }
    return tr;
}

double gdft_bcsr_trace_prod(const gdft_bcsr *A, const gdft_bcsr *B) {
    if (!A || !B || A->nblk != B->nblk)
        return 0.0;
    double tr = 0.0;
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea && pb < eb) {
            if (A->col_idx[pa] == B->col_idx[pb]) {
                const int64_t cnt = rm * A->blk_dim[A->col_idx[pa]];
                const double *sa = A->data + A->val_off[pa];
                const double *sb = B->data + B->val_off[pb];
                for (int64_t k = 0; k < cnt; k++)
                    tr += sa[k] * sb[k];
                pa++;
                pb++;
            } else if (A->col_idx[pa] < B->col_idx[pb]) {
                pa++;
            } else {
                pb++;
            }
        }
    }
    return tr;
}

double gdft_bcsr_frob(const gdft_bcsr *A) {
    if (!A)
        return 0.0;
    double s2 = 0.0;
    for (int64_t p = 0; p < A->nnz_blk; p++)
        s2 += A->frob[p] * A->frob[p];
    return sqrt(s2);
}

double gdft_bcsr_max_abs(const gdft_bcsr *A) {
    if (!A || A->nnz_blk == 0)
        return 0.0;
    const int64_t tv = A->val_off[A->nnz_blk];
    double mx = 0.0;
    for (int64_t i = 0; i < tv; i++) {
        const double v = fabs(A->data[i]);
        if (v > mx)
            mx = v;
    }
    return mx;
}

void gdft_bcsr_gershgorin(const gdft_bcsr *A, double *emin_out, double *emax_out) {
    double emin = 1e300, emax = -1e300;
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t r = 0; r < rm; r++) {
            double diag = 0.0, rad = 0.0;
            for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
                const int64_t bj = A->col_idx[p];
                const int64_t cm = A->blk_dim[bj];
                const double *blk = A->data + A->val_off[p] + r * cm;
                for (int64_t c = 0; c < cm; c++) {
                    if (bj == bi && c == r)
                        diag = blk[c];
                    else
                        rad += fabs(blk[c]);
                }
            }
            if (diag - rad < emin)
                emin = diag - rad;
            if (diag + rad > emax)
                emax = diag + rad;
        }
    }
    if (emin > emax) {
        emin = 0.0;
        emax = 1.0;
    }
    if (emin_out)
        *emin_out = emin;
    if (emax_out)
        *emax_out = emax;
}
