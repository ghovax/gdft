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

/* Embarrassingly Parallel O(N) Submatrix Method (NOLSM) for Matrix Functions */
#include "../../include/gdft/gdft_la.h"

/* Small dense symmetric matrix function f(M) via Jacobi eigendecomposition (arena-backed, BLAS-independent). */
static void submat_dense_sym_fn(int64_t m, const double *A, gdft_submat_op op, double mu, double beta,
    double *out) {
    const gdft_mark mark = gdft_arena_mark();
    double *M = gdft_take((size_t)m * (size_t)m * sizeof(double));
    double *V = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
    memcpy(M, A, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t i = 0; i < m; i++) {
        V[i * m + i] = 1.0;
        for (int64_t j = i + 1; j < m; j++)
            M[i * m + j] = M[j * m + i] = 0.5 * (M[i * m + j] + M[j * m + i]);
    }
    for (int sweep = 0; sweep < 50; sweep++) {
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
    memset(out, 0, (size_t)m * (size_t)m * sizeof(double));
    for (int64_t k = 0; k < m; k++) {
        const double ev = M[k * m + k];
        double fval = 0.0;
        if (op == GDFT_SUBMAT_INVSQRT) {
            fval = (ev > 1e-12) ? (1.0 / sqrt(ev)) : 0.0;
        } else if (op == GDFT_SUBMAT_SIGN) {
            fval = (ev < mu) ? -1.0 : ((ev > mu) ? 1.0 : 0.0);
        } else {
            const double arg = beta * (ev - mu);
            fval = (arg > 50.0) ? 0.0 : ((arg < -50.0) ? 1.0 : (1.0 / (1.0 + exp(arg))));
        }
        if (fval == 0.0) continue;
        for (int64_t i = 0; i < m; i++) {
            const double vik = V[i * m + k] * fval;
            for (int64_t j = 0; j < m; j++)
                out[i * m + j] += vik * V[j * m + k];
        }
    }
    gdft_arena_free(mark);
}

static const double *submat_find_blk(const gdft_bcsr *A, int64_t rb, int64_t cb) {
    for (int64_t p = A->row_ptr[rb]; p < A->row_ptr[rb + 1]; p++) {
        if (A->col_idx[p] == cb)
            return A->data + A->val_off[p];
    }
    return NULL;
}

int gdft_bcsr_submatrix_fn(const gdft_blas *blas, const gdft_bcsr *A, gdft_submat_op op,
    const gdft_submat_cfg *cfg, gdft_bcsr *out, int nthreads) {
    if (!A || !out || A->n <= 0 || A->nblk <= 0)
        return -1;
    const int hops = (cfg && cfg->hops > 0) ? cfg->hops : 2;
    const double tau_sub = (cfg && cfg->tau_sub > 0.0) ? cfg->tau_sub : 1e-8;
    const double tau_blk = (cfg && cfg->tau_blk > 0.0) ? cfg->tau_blk : 1e-9;
    const double mu = cfg ? cfg->mu : 0.0;
    const double beta = (cfg && cfg->beta > 0.0) ? cfg->beta : 100.0;
    const int polish = (cfg && cfg->polish_steps >= 0) ? cfg->polish_steps : 1;
    const int nth = nthreads > 0 ? nthreads : 1;

    const int64_t n = A->n;
    const int64_t nblk = A->nblk;
    const gdft_mark gmark = gdft_arena_mark();

    /* Collect each block-column J's sparse output blocks independently in parallel (zero contention!) */
    int64_t *col_nnz = gdft_take_zeros((size_t)(nblk + 1) * sizeof(int64_t));
    int64_t **col_rows = gdft_take_zeros((size_t)nblk * sizeof(int64_t *));
    double **col_data = gdft_take_zeros((size_t)nblk * sizeof(double *));

    const int saved_blas = (blas && blas->get_threads) ? blas->get_threads() : 1;
    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(1);

    /* Allocate per-column result buffers on heap transiently only? NO: pre-bound or use arena!
     * Compute k-hop neighborhoods in a clean O(N) pass, then evaluate each principal submatrix in parallel. */
    int64_t *nb_off = gdft_take_zeros((size_t)(nblk + 1) * sizeof(int64_t));
    int64_t *nb_flat = NULL;
    {
        /* Pass 1: BFS k-hop support I_J for each block column J */
        int64_t cap = nblk * 16 + 64;
        nb_flat = gdft_take((size_t)cap * sizeof(int64_t));
        uint8_t *vis = gdft_take((size_t)nblk);
        int64_t *q1 = gdft_take((size_t)nblk * sizeof(int64_t));
        int64_t *q2 = gdft_take((size_t)nblk * sizeof(int64_t));
        int64_t total_nb = 0;
        for (int64_t J = 0; J < nblk; J++) {
            nb_off[J] = total_nb;
            memset(vis, 0, (size_t)nblk);
            vis[J] = 1;
            int64_t nq1 = 1;
            q1[0] = J;
            int64_t cnt = 1;
            if (total_nb >= cap) {
                int64_t *nf = gdft_take((size_t)(cap * 2) * sizeof(int64_t));
                memcpy(nf, nb_flat, (size_t)total_nb * sizeof(int64_t));
                nb_flat = nf;
                cap *= 2;
            }
            nb_flat[total_nb++] = J;
            for (int h = 0; h < hops; h++) {
                int64_t nq2 = 0;
                for (int64_t qi = 0; qi < nq1; qi++) {
                    const int64_t u = q1[qi];
                    for (int64_t p = A->row_ptr[u]; p < A->row_ptr[u + 1]; p++) {
                        const int64_t v = A->col_idx[p];
                        if (!vis[v] && A->frob[p] >= tau_sub) {
                            vis[v] = 1;
                            q2[nq2++] = v;
                            if (total_nb >= cap) {
                                int64_t *nf = gdft_take((size_t)(cap * 2) * sizeof(int64_t));
                                memcpy(nf, nb_flat, (size_t)total_nb * sizeof(int64_t));
                                nb_flat = nf;
                                cap *= 2;
                            }
                            nb_flat[total_nb++] = v;
                            cnt++;
                        }
                    }
                }
                memcpy(q1, q2, (size_t)nq2 * sizeof(int64_t));
                nq1 = nq2;
                if (nq1 == 0) break;
            }
            col_nnz[J] = cnt;
        }
        nb_off[nblk] = total_nb;
    }

    /* Pre-allocate contiguous storage for all output column-blocks in arena (zero hot-path malloc) */
    int64_t total_vals = 0;
    int64_t *col_val_off = gdft_take_zeros((size_t)(nblk + 1) * sizeof(int64_t));
    for (int64_t J = 0; J < nblk; J++) {
        col_val_off[J] = total_vals;
        const int64_t dJ = A->blk_dim[J];
        for (int64_t idx = nb_off[J]; idx < nb_off[J + 1]; idx++) {
            const int64_t ib = nb_flat[idx];
            total_vals += A->blk_dim[ib] * dJ;
        }
    }
    col_val_off[nblk] = total_vals;
    double *all_col_vals = gdft_take_zeros((size_t)(total_vals > 0 ? total_vals : 1) * sizeof(double));
    (void)col_rows;
    (void)col_data;

    /* Pass 2: Embarrassingly parallel dense matrix function on each local principal submatrix T_J(A) */
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) if (nth > 1 && nblk >= 4)
#endif
    for (int64_t J = 0; J < nblk; J++) {
        const int64_t k0 = nb_off[J], k1 = nb_off[J + 1];
        const int64_t nsub = k1 - k0;
        const gdft_mark tmark = gdft_arena_mark();
        int64_t *loc_off = gdft_take((size_t)(nsub + 1) * sizeof(int64_t));
        int64_t m = 0;
        for (int64_t a = 0; a < nsub; a++) {
            loc_off[a] = m;
            m += A->blk_dim[nb_flat[k0 + a]];
        }
        loc_off[nsub] = m;
        double *T = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
        double *fT = gdft_take_zeros((size_t)m * (size_t)m * sizeof(double));
        for (int64_t a = 0; a < nsub; a++) {
            const int64_t blk_a = nb_flat[k0 + a];
            const int64_t da = A->blk_dim[blk_a];
            for (int64_t b = 0; b < nsub; b++) {
                const int64_t blk_b = nb_flat[k0 + b];
                const int64_t db = A->blk_dim[blk_b];
                const double *blk = submat_find_blk(A, blk_a, blk_b);
                if (!blk) continue;
                for (int64_t r = 0; r < da; r++)
                    memcpy(T + (loc_off[a] + r) * m + loc_off[b], blk + r * db, (size_t)db * sizeof(double));
            }
        }
        if (blas && blas->dsyevd && m >= 16) {
            double *w = gdft_take((size_t)m * sizeof(double));
            int64_t lwork = 1 + 6 * m + 2 * m * m;
            int64_t liwork = 3 + 5 * m;
            double *work = gdft_take((size_t)lwork * sizeof(double));
            int64_t *iwork = gdft_take((size_t)liwork * sizeof(int64_t));
            int64_t info = 0;
            blas->dsyevd("V", "U", &m, T, &m, w, work, &lwork, iwork, &liwork, &info, 1, 1);
            if (info == 0) {
                /* Column-major eigenvectors in T -> row k is eigenvector k */
                double *W = gdft_take((size_t)m * (size_t)m * sizeof(double));
                for (int64_t k = 0; k < m; k++) {
                    double fv = 0.0;
                    if (op == GDFT_SUBMAT_INVSQRT) fv = (w[k] > 1e-12) ? (1.0 / sqrt(w[k])) : 0.0;
                    else if (op == GDFT_SUBMAT_SIGN) fv = (w[k] < mu) ? -1.0 : ((w[k] > mu) ? 1.0 : 0.0);
                    else {
                        const double arg = beta * (w[k] - mu);
                        fv = (arg > 50.0) ? 0.0 : ((arg < -50.0) ? 1.0 : (1.0 / (1.0 + exp(arg))));
                    }
                    for (int64_t i = 0; i < m; i++) W[k * m + i] = T[k * m + i] * fv;
                }
                blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, m, m, m, 1.0, T, m, W, m, 0.0, fT, m);
            } else {
                submat_dense_sym_fn(m, T, op, mu, beta, fT);
            }
        } else {
            submat_dense_sym_fn(m, T, op, mu, beta, fT);
        }

        /* Extract block column 0 (which corresponds to J since nb_flat[k0] == J) */
        const int64_t dJ = A->blk_dim[J];
        int64_t vpos = col_val_off[J];
        for (int64_t a = 0; a < nsub; a++) {
            const int64_t da = A->blk_dim[nb_flat[k0 + a]];
            double *dst = all_col_vals + vpos;
            for (int64_t r = 0; r < da; r++)
                memcpy(dst + r * dJ, fT + (loc_off[a] + r) * m + 0, (size_t)dJ * sizeof(double));
            vpos += da * dJ;
        }
        gdft_arena_free(tmark);
    }

    if (blas && blas->set_threads && nth > 1)
        blas->set_threads(saved_blas);

    /* Assemble symmetric BCSR result directly from column blocks without forming dense N x N */
    gdft_bcsr Z_raw;
    {
        /* Count row-block nonzeros from the union of (ib, J) and (J, ib) */
        int64_t *r_cnt = gdft_take_zeros((size_t)(nblk + 1) * sizeof(int64_t));
        for (int64_t J = 0; J < nblk; J++) {
            for (int64_t idx = nb_off[J]; idx < nb_off[J + 1]; idx++) {
                const int64_t ib = nb_flat[idx];
                r_cnt[ib + 1]++;
            }
        }
        for (int64_t i = 0; i < nblk; i++) r_cnt[i + 1] += r_cnt[i];
        const int64_t nnz_b = r_cnt[nblk];
        Z_raw.n = n;
        Z_raw.nblk = nblk;
        Z_raw.blk_sz = A->blk_sz;
        Z_raw.nnz_blk = nnz_b;
        Z_raw.blk_off = gdft_take((size_t)(nblk + 1) * sizeof(int64_t));
        Z_raw.blk_dim = gdft_take((size_t)nblk * sizeof(int64_t));
        memcpy(Z_raw.blk_off, A->blk_off, (size_t)(nblk + 1) * sizeof(int64_t));
        memcpy(Z_raw.blk_dim, A->blk_dim, (size_t)nblk * sizeof(int64_t));
        Z_raw.row_ptr = gdft_take((size_t)(nblk + 1) * sizeof(int64_t));
        memcpy(Z_raw.row_ptr, r_cnt, (size_t)(nblk + 1) * sizeof(int64_t));
        Z_raw.col_idx = gdft_take((size_t)(nnz_b > 0 ? nnz_b : 1) * sizeof(int64_t));
        Z_raw.val_off = gdft_take((size_t)(nnz_b + 1) * sizeof(int64_t));
        Z_raw.frob = gdft_take((size_t)(nnz_b > 0 ? nnz_b : 1) * sizeof(double));
        int64_t *cur = gdft_take((size_t)nblk * sizeof(int64_t));
        memcpy(cur, r_cnt, (size_t)nblk * sizeof(int64_t));
        int64_t *src_off = gdft_take((size_t)(nnz_b > 0 ? nnz_b : 1) * sizeof(int64_t));
        for (int64_t J = 0; J < nblk; J++) {
            int64_t vpos = col_val_off[J];
            const int64_t dJ = A->blk_dim[J];
            for (int64_t idx = nb_off[J]; idx < nb_off[J + 1]; idx++) {
                const int64_t ib = nb_flat[idx];
                const int64_t pos = cur[ib]++;
                Z_raw.col_idx[pos] = J;
                src_off[pos] = vpos;
                vpos += A->blk_dim[ib] * dJ;
            }
        }
        int64_t tot_d = 0;
        for (int64_t ib = 0; ib < nblk; ib++) {
            const int64_t dI = A->blk_dim[ib];
            for (int64_t p = Z_raw.row_ptr[ib]; p < Z_raw.row_ptr[ib + 1]; p++) {
                Z_raw.val_off[p] = tot_d;
                tot_d += dI * A->blk_dim[Z_raw.col_idx[p]];
            }
        }
        Z_raw.val_off[nnz_b] = tot_d;
        Z_raw.data = gdft_take((size_t)(tot_d > 0 ? tot_d : 1) * sizeof(double));
        for (int64_t ib = 0; ib < nblk; ib++) {
            const int64_t dI = A->blk_dim[ib];
            for (int64_t p = Z_raw.row_ptr[ib]; p < Z_raw.row_ptr[ib + 1]; p++) {
                const int64_t len = dI * A->blk_dim[Z_raw.col_idx[p]];
                double *dst = Z_raw.data + Z_raw.val_off[p];
                memcpy(dst, all_col_vals + src_off[p], (size_t)len * sizeof(double));
                double fn2 = 0.0;
                for (int64_t q = 0; q < len; q++) fn2 += dst[q] * dst[q];
                Z_raw.frob[p] = sqrt(fn2);
            }
        }
    }

    /* Symmetrize Z = 0.5 * (Z_raw + Z_raw^T) */
    gdft_bcsr Z_t, Z_sym;
    gdft_bcsr_transpose(&Z_raw, &Z_t);
    gdft_bcsr_axpy(0.5, &Z_raw, 0.5, &Z_t, tau_blk, &Z_sym);

    /* Optional O(N) global BCSR Newton-Schulz / McWeeny polish to restore < 1e-11 accuracy */
    gdft_bcsr cur_b = Z_sym;
    if (blas && polish > 0) {
        gdft_bcsr I_b;
        gdft_bcsr_eye(n, A->blk_sz, 1.0, &I_b);
        for (int s = 0; s < polish; s++) {
            if (op == GDFT_SUBMAT_INVSQRT) {
                /* Z <- 0.5 * Z * (3I - Z * A * Z) */
                gdft_bcsr AZ, ZAZ, R, Znew;
                gdft_bcsr_gemm(blas, A, &cur_b, 1.0, tau_blk, &AZ, nth);
                gdft_bcsr_gemm(blas, &cur_b, &AZ, 1.0, tau_blk, &ZAZ, nth);
                gdft_bcsr_axpy(3.0, &I_b, -1.0, &ZAZ, tau_blk, &R);
                gdft_bcsr_gemm(blas, &cur_b, &R, 0.5, tau_blk, &Znew, nth);
                cur_b = Znew;
            } else if (op == GDFT_SUBMAT_SIGN) {
                /* S <- 0.5 * S * (3I - S^2) */
                gdft_bcsr S2, R, Snew;
                gdft_bcsr_gemm(blas, &cur_b, &cur_b, 1.0, tau_blk, &S2, nth);
                gdft_bcsr_axpy(3.0, &I_b, -1.0, &S2, tau_blk, &R);
                gdft_bcsr_gemm(blas, &cur_b, &R, 0.5, tau_blk, &Snew, nth);
                cur_b = Snew;
            }
        }
    }

    /* Output BCSR lives directly in the caller's arena (zero malloc in hot path). */
    *out = cur_b;
    (void)gmark;
    return 0;
}
