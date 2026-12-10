/* Arena-backed Block-Compressed Sparse Row (BCSR) linear algebra engine. */
#include "../../include/gdft/gdft_bcsr.h"
#include "../../include/gdft/gdft_arena.h"
#include "../../include/gdft/gdft_parallel.h"
#ifdef _OPENMP
#include <omp.h>
static inline int _bcsr_tid(void) { return omp_get_thread_num(); }
static inline int _bcsr_max_thr(void) {
    if (omp_in_parallel())
        return 1;
    const int n = omp_get_max_threads();
    return n > 0 ? n : 1;
}
#else
static inline int _bcsr_tid(void) { return 0; }
static inline int _bcsr_max_thr(void) { return 1; }
#endif
#include "../../include/gdft/gdft_linalg.h"
#include "../../include/gdft/gdft_scratch.h"
#include "../../include/gdft/gdft_trc.h"
#include <math.h>
#include <string.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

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

static double blk_frob(const double *restrict p, int64_t cnt) {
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
    if (!C->blk_off || !C->blk_dim || !C->row_ptr)
        return -1;
    memcpy(C->blk_off, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(C->blk_dim, A->blk_dim, (size_t)nb * sizeof(int64_t));

    /* Symbolic pass: count surviving output blocks per row using Cauchy-Schwarz Frobenius screening */
    const int nt = nthreads > 1 ? nthreads : 1;
    const int use_nt = (nb >= 8 && nt > 1) ? nt : 1;
    const gdft_mark m_sym = gdft_arena_mark();
    int64_t *row_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    int64_t *t_mark = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    if (!row_cnt || !t_mark) {
        gdft_arena_free(m_sym);
        return -1;
    }
    for (int64_t i = 0; i < (int64_t)use_nt * nb; i++)
        t_mark[i] = -1;

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt)
#endif
    for (int64_t bi = 0; bi < nb; bi++) {
        const int tid = _bcsr_tid();
        int64_t *mk = t_mark + (int64_t)tid * nb;
        int64_t cnt = 0;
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
                }
            }
        }
        row_cnt[bi] = cnt;
    }

    int64_t total_nnz = 0, total_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C->row_ptr[bi] = total_nnz;
        total_nnz += row_cnt[bi];
        total_vals += row_cnt[bi] * A->blk_dim[bi] * bs;
    }
    C->row_ptr[nb] = total_nnz;
    C->nnz_blk = total_nnz;
    gdft_arena_free(m_sym);

    /* Allocate output arrays on caller arena, then use a balanced inner mark for numeric scratch */
    int64_t *fin_col = gdft_take((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(int64_t));
    int64_t *fin_voff = gdft_take((size_t)(total_nnz + 1) * sizeof(int64_t));
    double *fin_frob = gdft_take((size_t)(total_nnz > 0 ? total_nnz : 1) * sizeof(double));
    double *fin_data = gdft_take((size_t)(total_vals > 0 ? total_vals : 1) * sizeof(double));
    if (!fin_col || !fin_voff || !fin_frob || !fin_data)
        return -1;

    const gdft_mark m_num = gdft_arena_mark();
    int64_t *row_ptr_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *row_voff_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *actual_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    if (!row_ptr_ub || !row_voff_ub || !actual_cnt) {
        gdft_arena_free(m_num);
        return -1;
    }
    memcpy(row_ptr_ub, C->row_ptr, (size_t)(nb + 1) * sizeof(int64_t));
    int64_t vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        row_voff_ub[bi] = vo;
        vo += (row_ptr_ub[bi + 1] - row_ptr_ub[bi]) * A->blk_dim[bi] * bs;
    }
    row_voff_ub[nb] = vo;

    /* Per-thread row accumulator buffer (nb * bs * bs doubles) + col list */
    double *t_acc = gdft_take((size_t)use_nt * (size_t)nb * (size_t)(bs * bs) * sizeof(double));
    int64_t *t_cols = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    int64_t *t_mark_num = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    if (!row_ptr_ub || !row_voff_ub || !actual_cnt || !t_acc || !t_cols || !t_mark_num) {
        gdft_arena_free(m_num);
        return -1;
    }
    for (int64_t i = 0; i < (int64_t)use_nt * nb; i++)
        t_mark_num[i] = -1;

    const int prev_bt = blas->get_threads ? blas->get_threads() : 1;
    if (use_nt > 1 && blas->set_threads)
        blas->set_threads(1);

#ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt)
#endif
    for (int64_t bi = 0; bi < nb; bi++) {
        const int tid = _bcsr_tid();
        int64_t *mk = t_mark_num + (int64_t)tid * nb;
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
                fin_col[w + kept] = bj;
                fin_frob[w + kept] = fn;
                memcpy(fin_data + dv, Cb, (size_t)(rm * cm) * sizeof(double));
                dv += rm * cm;
                kept++;
            }
        }
        actual_cnt[bi] = kept;
    }

    if (use_nt > 1 && blas->set_threads)
        blas->set_threads(prev_bt);

    /* Compact surviving blocks in-place (dst_idx <= w + k and dst_v <= src_v always) */
    int64_t dst_idx = 0, dst_v = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        C->row_ptr[bi] = dst_idx;
        const int64_t rm = A->blk_dim[bi];
        const int64_t w = row_ptr_ub[bi];
        int64_t src_v = row_voff_ub[bi];
        for (int64_t k = 0; k < actual_cnt[bi]; k++) {
            const int64_t bj = fin_col[w + k];
            const int64_t cm = B->blk_dim[bj];
            fin_col[dst_idx] = bj;
            fin_frob[dst_idx] = fin_frob[w + k];
            fin_voff[dst_idx] = dst_v;
            if (dst_v != src_v)
                memmove(fin_data + dst_v, fin_data + src_v, (size_t)(rm * cm) * sizeof(double));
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
    gdft_arena_free(m_num);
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

void gdft_bcsr_solv_cfg_init(gdft_bcsr_solv_cfg *cfg) {
    if (!cfg)
        return;
    memset(cfg, 0, sizeof(*cfg));
    cfg->tau_blk = GDFT_BCSR_DEF_TAU;
    cfg->ns_tol = GDFT_BCSR_DEF_NS_TOL;
    cfg->ns_maxit = GDFT_BCSR_DEF_NS_MAXIT;
    cfg->ns_damp = GDFT_BCSR_DEF_NS_DAMP;
    cfg->sp2_tol = GDFT_BCSR_DEF_SP2_TOL;
    cfg->sp2_maxit = GDFT_BCSR_DEF_SP2_MAXIT;
    cfg->sp2_trace_tol = GDFT_BCSR_DEF_SP2_TRACE_TOL;
    cfg->sp2_degen_iter = GDFT_BCSR_DEF_SP2_DEGEN_ITER;
    cfg->sp2_degen_tol = GDFT_BCSR_DEF_SP2_DEGEN_TOL;
    cfg->lanczos_k = GDFT_BCSR_DEF_LANCZOS_K;
    cfg->lanczos_tol = GDFT_BCSR_DEF_LANCZOS_TOL;
    cfg->lanczos_pad = GDFT_BCSR_DEF_LANCZOS_PAD;
    cfg->fermi_tol = GDFT_BCSR_DEF_FERMI_TOL;
    cfg->fermi_maxit = GDFT_BCSR_DEF_FERMI_MAXIT;
    cfg->fermi_ns_iter = GDFT_BCSR_DEF_FERMI_NS_ITER;
    cfg->fermi_max_depth = GDFT_BCSR_DEF_FERMI_MAX_DEPTH;
    cfg->fermi_hw_cut = GDFT_BCSR_DEF_FERMI_HW_CUT;
    cfg->slot_u = 7;
    cfg->slot_panel = 8;
}

int gdft_spatial_grid_build(int natm, const double *xyz, double r_cut, int min_hash_cap, gdft_spatial_grid *g) {
    if (natm <= 0 || !xyz || !g)
        return -1;
    int hcap = (min_hash_cap > 0) ? min_hash_cap : GDFT_BCSR_DEF_HASH_CAP;
    int p2 = 1;
    while (p2 < hcap || p2 < 4 * natm)
        p2 <<= 1;
    hcap = p2;
    g->natm = natm;
    g->hmask = hcap - 1;
    g->inv_cell = (r_cut > 1e-6) ? (1.0 / r_cut) : 1.0;
    double ox = xyz[0], oy = xyz[1], oz = xyz[2];
    for (int a = 1; a < natm; a++) {
        if (xyz[3 * a + 0] < ox) ox = xyz[3 * a + 0];
        if (xyz[3 * a + 1] < oy) oy = xyz[3 * a + 1];
        if (xyz[3 * a + 2] < oz) oz = xyz[3 * a + 2];
    }
    g->ox = ox;
    g->oy = oy;
    g->oz = oz;
    g->head = gdft_take((size_t)hcap * sizeof(int));
    g->next = gdft_take((size_t)natm * sizeof(int));
    g->cxyz = gdft_take((size_t)(3 * natm) * sizeof(int));
    if (!g->head || !g->next || !g->cxyz)
        return -2;
    for (int i = 0; i < hcap; i++)
        g->head[i] = -1;
    for (int a = 0; a < natm; a++) {
        const int cx = (int)floor((xyz[3 * a + 0] - ox) * g->inv_cell);
        const int cy = (int)floor((xyz[3 * a + 1] - oy) * g->inv_cell);
        const int cz = (int)floor((xyz[3 * a + 2] - oz) * g->inv_cell);
        g->cxyz[3 * a + 0] = cx;
        g->cxyz[3 * a + 1] = cy;
        g->cxyz[3 * a + 2] = cz;
        const uint32_t h = gdft_spatial_cell_hash(cx, cy, cz, g->hmask);
        g->next[a] = g->head[h];
        g->head[h] = a;
    }
    return 0;
}

static inline uint32_t bcsr_morton_part(uint32_t v) {
    v &= 0x3ffu;
    v = (v | (v << 16)) & 0x030000ffu;
    v = (v | (v << 8)) & 0x0300f00fu;
    v = (v | (v << 4)) & 0x030c30c3u;
    v = (v | (v << 2)) & 0x09249249u;
    return v;
}

int gdft_morton_order(int natm, const double *xyz, int *perm) {
    if (natm <= 0 || !xyz || !perm)
        return -1;
    const gdft_mark mk = gdft_arena_mark();
    uint32_t *keys = gdft_take((size_t)natm * sizeof(uint32_t));
    int *tmp_idx = gdft_take((size_t)natm * sizeof(int));
    uint32_t *tmp_key = gdft_take((size_t)natm * sizeof(uint32_t));
    if (!keys || !tmp_idx || !tmp_key) {
        gdft_arena_free(mk);
        return -2;
    }
    double mn[3] = { xyz[0], xyz[1], xyz[2] };
    double mx[3] = { xyz[0], xyz[1], xyz[2] };
    for (int a = 1; a < natm; a++) {
        for (int d = 0; d < 3; d++) {
            const double v = xyz[3 * a + d];
            if (v < mn[d]) mn[d] = v;
            if (v > mx[d]) mx[d] = v;
        }
    }
    double span = mx[0] - mn[0];
    if (mx[1] - mn[1] > span) span = mx[1] - mn[1];
    if (mx[2] - mn[2] > span) span = mx[2] - mn[2];
    const double inv_span = (span > 1e-6) ? (1023.0 / span) : 0.0;
    for (int a = 0; a < natm; a++) {
        int ix = (int)((xyz[3 * a + 0] - mn[0]) * inv_span);
        int iy = (int)((xyz[3 * a + 1] - mn[1]) * inv_span);
        int iz = (int)((xyz[3 * a + 2] - mn[2]) * inv_span);
        if (ix < 0) ix = 0; else if (ix > 1023) ix = 1023;
        if (iy < 0) iy = 0; else if (iy > 1023) iy = 1023;
        if (iz < 0) iz = 0; else if (iz > 1023) iz = 1023;
        keys[a] = bcsr_morton_part((uint32_t)ix) | (bcsr_morton_part((uint32_t)iy) << 1)
            | (bcsr_morton_part((uint32_t)iz) << 2);
        perm[a] = a;
    }
    int cnt[1024];
    for (int pass = 0; pass < 3; pass++) {
        const int shift = pass * 10;
        memset(cnt, 0, sizeof(cnt));
        for (int a = 0; a < natm; a++)
            cnt[(keys[a] >> shift) & 1023u]++;
        int sum = 0;
        for (int b = 0; b < 1024; b++) {
            const int c = cnt[b];
            cnt[b] = sum;
            sum += c;
        }
        for (int a = 0; a < natm; a++) {
            const uint32_t bucket = (keys[a] >> shift) & 1023u;
            const int dst = cnt[bucket]++;
            tmp_key[dst] = keys[a];
            tmp_idx[dst] = perm[a];
        }
        memcpy(keys, tmp_key, (size_t)natm * sizeof(uint32_t));
        memcpy(perm, tmp_idx, (size_t)natm * sizeof(int));
    }
    gdft_arena_free(mk);
    return 0;
}


static void bcsr_rcb_rec(int *perm, const double *xyz, int lo, int hi) {
    while (hi - lo > 1) {
        double mn[3] = { xyz[3 * perm[lo] + 0], xyz[3 * perm[lo] + 1], xyz[3 * perm[lo] + 2] };
        double mx[3] = { mn[0], mn[1], mn[2] };
        for (int i = lo + 1; i < hi; i++) {
            const double *p = xyz + 3 * perm[i];
            if (p[0] < mn[0]) mn[0] = p[0]; else if (p[0] > mx[0]) mx[0] = p[0];
            if (p[1] < mn[1]) mn[1] = p[1]; else if (p[1] > mx[1]) mx[1] = p[1];
            if (p[2] < mn[2]) mn[2] = p[2]; else if (p[2] > mx[2]) mx[2] = p[2];
        }
        int ax = 0;
        double span = mx[0] - mn[0];
        if (mx[1] - mn[1] > span) { span = mx[1] - mn[1]; ax = 1; }
        if (mx[2] - mn[2] > span) { span = mx[2] - mn[2]; ax = 2; }
        if (span <= 1e-12)
            return;
        const double cut = 0.5 * (mn[ax] + mx[ax]);
        int mid = lo;
        for (int i = lo; i < hi; i++) {
            if (xyz[3 * perm[i] + ax] < cut) {
                const int t = perm[mid]; perm[mid] = perm[i]; perm[i] = t;
                mid++;
            }
        }
        if (mid == lo || mid == hi)
            mid = lo + (hi - lo) / 2;
        if (mid - lo < hi - mid) {
            bcsr_rcb_rec(perm, xyz, lo, mid);
            lo = mid;
        } else {
            bcsr_rcb_rec(perm, xyz, mid, hi);
            hi = mid;
        }
    }
}

int gdft_rcb_order(int natm, const double *xyz, int *perm) {
    if (natm <= 0 || !xyz || !perm)
        return -1;
    for (int a = 0; a < natm; a++)
        perm[a] = a;
    bcsr_rcb_rec(perm, xyz, 0, natm);
    return 0;
}
static inline void *bcsr_scr_alloc(int slot, size_t needed, size_t max_cap) {
    size_t sz = needed;
    if (sz < 4096) {
        sz = 4096;
    } else if (sz < (2u << 20)) {
        size_t p = 4096;
        while (p < sz)
            p <<= 1;
        sz = p;
    } else {
        sz = ((needed + (needed >> 2) + ((1u << 20) - 1u)) & ~((size_t)(1u << 20) - 1u));
    }
    if (sz > max_cap && needed <= max_cap)
        sz = max_cap;
    return gdft_scr(slot, sz);
}

int gdft_bcsr_save(const gdft_bcsr *src, int slot, gdft_bcsr *dst) {
    if (!src || !dst)
        return -1;
    const gdft_bcsr s = *src;
    const int64_t nb = s.nblk;
    const int64_t nnz = s.nnz_blk;
    const int64_t nvals = (nnz > 0) ? s.val_off[nnz] : 0;
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(nnz > 0 ? nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(nnz > 0 ? nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(nvals > 0 ? nvals : 1) * sizeof(double);
    const size_t total = s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da;
    const size_t max_cap = (size_t)(s.n * s.n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)bcsr_scr_alloc(slot, total, max_cap);
    if (!buf)
        return -2;
    size_t off = 0;
    dst->n = s.n;
    dst->nblk = nb;
    dst->blk_sz = s.blk_sz;
    dst->nnz_blk = nnz;
    dst->blk_off = (int64_t *)(buf + off); off += s_bo;
    dst->blk_dim = (int64_t *)(buf + off); off += s_bd;
    dst->row_ptr = (int64_t *)(buf + off); off += s_rp;
    dst->col_idx = (int64_t *)(buf + off); off += s_ci;
    dst->val_off = (int64_t *)(buf + off); off += s_vo;
    dst->frob = (double *)(buf + off); off += s_fr;
    dst->data = (double *)(buf + off);
    memcpy(dst->blk_off, s.blk_off, s_bo);
    memcpy(dst->blk_dim, s.blk_dim, s_bd);
    memcpy(dst->row_ptr, s.row_ptr, s_rp);
    if (nnz > 0) {
        memcpy(dst->col_idx, s.col_idx, (size_t)nnz * sizeof(int64_t));
        memcpy(dst->frob, s.frob, (size_t)nnz * sizeof(double));
    }
    memcpy(dst->val_off, s.val_off, s_vo);
    if (nvals > 0)
        memcpy(dst->data, s.data, (size_t)nvals * sizeof(double));
    return 0;
}

static void bcsr_blk_transpose(const double *restrict src, double *restrict dst, int64_t rm, int64_t cm) {
    for (int64_t r0 = 0; r0 < rm; r0 += 8) {
        const int64_t r1 = (r0 + 8 < rm) ? (r0 + 8) : rm;
        for (int64_t c0 = 0; c0 < cm; c0 += 8) {
            const int64_t c1 = (c0 + 8 < cm) ? (c0 + 8) : cm;
            for (int64_t r = r0; r < r1; r++) {
                const double *sr = src + r * cm;
                for (int64_t c = c0; c < c1; c++)
                    dst[c * rm + r] = sr[c];
            }
        }
    }
}

static inline int64_t bcsr_lower_bound(const int64_t *cols, int64_t lo, int64_t hi, int64_t target) {
    while (lo < hi) {
        const int64_t mid = lo + ((hi - lo) >> 1);
        if (cols[mid] < target)
            lo = mid + 1;
        else
            hi = mid;
    }
    return lo;
}

enum { _BCSR_TILE_BLK = 4, _BCSR_KCHUNK_BLK = 8 };

typedef struct {
    int64_t I, J;
    int64_t b_off, v_off;
} _bcsr_tile;

static void bcsr_sb_fmax(const gdft_bcsr *M, const double *rscale_max, int by_col,
    int64_t nsb, double *sb_fmax) {
    const int64_t nb = M->nblk;
    memset(sb_fmax, 0, (size_t)(nsb * nb) * sizeof(double));
    if (!by_col) {
        for (int64_t bi = 0; bi < nb; bi++) {
            const int64_t sb = bi / _BCSR_TILE_BLK;
            double *dst = sb_fmax + sb * nb;
            for (int64_t p = M->row_ptr[bi]; p < M->row_ptr[bi + 1]; p++) {
                const int64_t bk = M->col_idx[p];
                const double f = M->frob[p] * (rscale_max ? rscale_max[bk] : 1.0);
                if (f > dst[bk]) dst[bk] = f;
            }
        }
    } else {
        for (int64_t bk = 0; bk < nb; bk++) {
            for (int64_t p = M->row_ptr[bk]; p < M->row_ptr[bk + 1]; p++) {
                const int64_t bj = M->col_idx[p];
                const int64_t sb = bj / _BCSR_TILE_BLK;
                const double f = M->frob[p];
                double *dst = sb_fmax + sb * nb + bk;
                if (f > *dst) *dst = f;
            }
        }
    }
}

static int64_t bcsr_gemm_build_tiles(const gdft_bcsr *A, const double *a_sb, const double *b_sb,
    double abs_a, double tau_blk, int sym_sq, int64_t nsb, _bcsr_tile *tiles,
    int64_t *ub_blk_out, int64_t *ub_val_out) {
    const int64_t nb = A->nblk;
    int64_t nt = 0, ub_blk = 0, ub_val = 0;
    for (int64_t I = 0; I < nsb; I++) {
        const double *af = a_sb + I * nb;
        const int64_t bi0 = I * _BCSR_TILE_BLK;
        const int64_t bi1 = (bi0 + _BCSR_TILE_BLK < nb) ? (bi0 + _BCSR_TILE_BLK) : nb;
        const int64_t j0 = sym_sq ? I : 0;
        for (int64_t J = j0; J < nsb; J++) {
            const double *bf = b_sb + J * nb;
            int active = 0;
            for (int64_t bk = 0; bk < nb; bk++) {
                if (abs_a * af[bk] * bf[bk] >= tau_blk) {
                    active = 1;
                    break;
                }
            }
            if (!active)
                continue;
            const int64_t bj0 = J * _BCSR_TILE_BLK;
            const int64_t bj1 = (bj0 + _BCSR_TILE_BLK < nb) ? (bj0 + _BCSR_TILE_BLK) : nb;
            int64_t mb = 0, mv = 0;
            for (int64_t bi = bi0; bi < bi1; bi++) {
                const int64_t rm = A->blk_dim[bi];
                const int64_t bs0 = (sym_sq && I == J) ? bi : bj0;
                for (int64_t bj = bs0; bj < bj1; bj++) {
                    mb++;
                    mv += rm * A->blk_dim[bj];
                }
            }
            tiles[nt].I = I;
            tiles[nt].J = J;
            tiles[nt].b_off = ub_blk;
            tiles[nt].v_off = ub_val;
            ub_blk += mb;
            ub_val += mv;
            nt++;
        }
    }
    *ub_blk_out = ub_blk;
    *ub_val_out = ub_val;
    return nt;
}

static void bcsr_pack_row_panel(const gdft_bcsr *M, const double *rscale, int64_t nr, const int64_t *r_bi,
    const int64_t *r_off, int64_t kc, const int64_t *k_bk, const int64_t *k_off, int64_t k_act, double *panel) {
    for (int64_t ri = 0; ri < nr; ri++) {
        const int64_t bi = r_bi[ri];
        const int64_t rm = M->blk_dim[bi];
        double *dst_row = panel + r_off[ri] * k_act;
        int64_t p = bcsr_lower_bound(M->col_idx, M->row_ptr[bi], M->row_ptr[bi + 1], k_bk[0]);
        const int64_t pe = M->row_ptr[bi + 1];
        for (int64_t ki = 0; ki < kc; ki++) {
            const int64_t bk = k_bk[ki];
            const int64_t km = M->blk_dim[bk];
            const int64_t ko = k_off[ki];
            while (p < pe && M->col_idx[p] < bk)
                p++;
            if (p < pe && M->col_idx[p] == bk) {
                const double *src = M->data + M->val_off[p];
                if (rscale) {
                    const double *restrict sc = rscale + M->blk_off[bk];
                    for (int64_t r = 0; r < rm; r++) {
                        const double *restrict sr = src + r * km;
                        double *restrict dr = dst_row + r * k_act + ko;
                        int64_t k = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
                        for (; k + 4 <= km; k += 4) {
                            vst1q_f64(dr + k, vmulq_f64(vld1q_f64(sr + k), vld1q_f64(sc + k)));
                            vst1q_f64(dr + k + 2, vmulq_f64(vld1q_f64(sr + k + 2), vld1q_f64(sc + k + 2)));
                        }
#elif defined(__AVX2__) && defined(__FMA__)
                        for (; k + 4 <= km; k += 4)
                            _mm256_storeu_pd(dr + k, _mm256_mul_pd(_mm256_loadu_pd(sr + k), _mm256_loadu_pd(sc + k)));
#endif
                        for (; k < km; k++)
                            dr[k] = sr[k] * sc[k];
                    }
                } else {
                    for (int64_t r = 0; r < rm; r++)
                        memcpy(dst_row + r * k_act + ko, src + r * km, (size_t)km * sizeof(double));
                }
                p++;
            } else {
                for (int64_t r = 0; r < rm; r++)
                    memset(dst_row + r * k_act + ko, 0, (size_t)km * sizeof(double));
            }
        }
    }
}

static void bcsr_pack_col_panel(const gdft_bcsr *B, int64_t kc, const int64_t *k_bk, const int64_t *k_off,
    int64_t nc, const int64_t *c_bj, const int64_t *c_off, int64_t n_act, double *panel) {
    for (int64_t ki = 0; ki < kc; ki++) {
        const int64_t bk = k_bk[ki];
        const int64_t km = B->blk_dim[bk];
        double *dst_k = panel + k_off[ki] * n_act;
        int64_t p = bcsr_lower_bound(B->col_idx, B->row_ptr[bk], B->row_ptr[bk + 1], c_bj[0]);
        const int64_t pe = B->row_ptr[bk + 1];
        for (int64_t ci = 0; ci < nc; ci++) {
            const int64_t bj = c_bj[ci];
            const int64_t cm = B->blk_dim[bj];
            const int64_t co = c_off[ci];
            while (p < pe && B->col_idx[p] < bj)
                p++;
            if (p < pe && B->col_idx[p] == bj) {
                const double *src = B->data + B->val_off[p];
                for (int64_t r = 0; r < km; r++)
                    memcpy(dst_k + r * n_act + co, src + r * cm, (size_t)cm * sizeof(double));
                p++;
            } else {
                for (int64_t r = 0; r < km; r++)
                    memset(dst_k + r * n_act + co, 0, (size_t)cm * sizeof(double));
            }
        }
    }
}

static inline double bcsr_copy_frob2(const double *restrict src, double *restrict dst, int64_t cm) {
    double s2 = 0.0;
    int64_t c = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t acc0 = vdupq_n_f64(0.0), acc1 = vdupq_n_f64(0.0);
    for (; c + 4 <= cm; c += 4) {
        const float64x2_t v0 = vld1q_f64(src + c);
        const float64x2_t v1 = vld1q_f64(src + c + 2);
        vst1q_f64(dst + c, v0);
        vst1q_f64(dst + c + 2, v1);
        acc0 = vfmaq_f64(acc0, v0, v0);
        acc1 = vfmaq_f64(acc1, v1, v1);
    }
    acc0 = vaddq_f64(acc0, acc1);
    s2 = vgetq_lane_f64(acc0, 0) + vgetq_lane_f64(acc0, 1);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d acc = _mm256_setzero_pd();
    for (; c + 4 <= cm; c += 4) {
        const __m256d v = _mm256_loadu_pd(src + c);
        _mm256_storeu_pd(dst + c, v);
        acc = _mm256_fmadd_pd(v, v, acc);
    }
    const __m128d lo = _mm256_castpd256_pd128(acc);
    const __m128d hi = _mm256_extractf128_pd(acc, 1);
    const __m128d sum2 = _mm_add_pd(lo, hi);
    s2 = _mm_cvtsd_f64(sum2) + _mm_cvtsd_f64(_mm_unpackhi_pd(sum2, sum2));
#endif
    for (; c < cm; c++) {
        const double v = src[c];
        dst[c] = v;
        s2 += v * v;
    }
    return s2;
}

static void bcsr_extract_tile_blocks(const gdft_bcsr *A, const double *restrict c_tile, int64_t n_act,
    int64_t nr, const int64_t *r_bi, const int64_t *r_off, int64_t nc, const int64_t *c_bj, const int64_t *c_off,
    int diag_sym, int used_dsyrk, double tau_blk, int64_t b0, int64_t v0,
    int64_t *u_bi, int64_t *u_bj, double *u_frob, int64_t *u_voff, double *restrict u_data, int64_t *cnt_out) {
    const double tau2 = tau_blk * tau_blk;
    int64_t w = 0, vo = 0;
    for (int64_t ri = 0; ri < nr; ri++) {
        const int64_t bi = r_bi[ri];
        const int64_t rm = A->blk_dim[bi];
        const int64_t ci0 = diag_sym ? ri : 0;
        for (int64_t ci = ci0; ci < nc; ci++) {
            const int64_t bj = c_bj[ci];
            const int64_t cm = A->blk_dim[bj];
            double *restrict dst = u_data + v0 + vo;
            double s2 = 0.0;
            if (used_dsyrk && ri == ci) {
                for (int64_t r = 0; r < rm; r++) {
                    const double *restrict sr = c_tile + (r_off[ri] + r) * n_act + c_off[ci];
                    const double vd = sr[r];
                    dst[r * rm + r] = vd;
                    s2 += vd * vd;
                    for (int64_t c = r + 1; c < rm; c++) {
                        const double v = sr[c];
                        dst[r * rm + c] = v;
                        dst[c * rm + r] = v;
                        s2 += 2.0 * v * v;
                    }
                }
            } else {
                for (int64_t r = 0; r < rm; r++) {
                    const double *restrict sr = c_tile + (r_off[ri] + r) * n_act + c_off[ci];
                    double *restrict dr = dst + r * cm;
                    s2 += bcsr_copy_frob2(sr, dr, cm);
                }
            }
            if (s2 >= tau2) {
                u_bi[b0 + w] = bi;
                u_bj[b0 + w] = bj;
                u_frob[b0 + w] = sqrt(s2);
                u_voff[b0 + w] = v0 + vo;
                vo += rm * cm;
                w++;
            }
        }
    }
    *cnt_out = w;
}

static void bcsr_gemm_numeric_tiles(const gdft_blas *bl, const gdft_bcsr *A, const gdft_bcsr *B,
    const double *b_rscale, const double *a_sb, const double *b_sb, double alpha, double tau_blk,
    int sym_sq, int sym_aa, int use_nt, int64_t nt, const _bcsr_tile *tiles, const int64_t *sched,
    int64_t *t_klist, double *t_panel, int64_t *tile_cnt,
    int64_t *u_bi, int64_t *u_bj, double *u_frob, int64_t *u_voff, double *u_data) {
    const int64_t nb = A->nblk, bs = A->blk_sz;
    const int64_t max_m = _BCSR_TILE_BLK * bs;
    const int64_t max_k = _BCSR_KCHUNK_BLK * bs;
    const int64_t c_sz = max_m * max_m;
    const int64_t ab_sz = max_m * max_k;
    const int64_t panel_stride = c_sz + 2 * ab_sz;
    const double abs_a = fabs(alpha);

    const int prev_bt = bl->get_threads ? bl->get_threads() : 1;
    if (use_nt > 1 && bl->set_threads)
        bl->set_threads(1);

    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt)
    for (int64_t si = 0; si < nt; si++) {
        const int64_t t = sched[si];
        const int tid = _bcsr_tid();
        int64_t *klist = t_klist + (int64_t)tid * nb;
        double *c_tile = t_panel + (int64_t)tid * panel_stride;
        double *a_tile = c_tile + c_sz;
        double *b_tile = a_tile + ab_sz;
        const int64_t I = tiles[t].I, J = tiles[t].J;
        const double *af = a_sb + I * nb;
        const double *bf = b_sb + J * nb;
        int64_t nk = 0;
        for (int64_t bk = 0; bk < nb; bk++) {
            if (abs_a * af[bk] * bf[bk] >= tau_blk)
                klist[nk++] = bk;
        }
        if (nk == 0) {
            tile_cnt[t] = 0;
            continue;
        }
        const int64_t bi0 = I * _BCSR_TILE_BLK;
        const int64_t bi1 = (bi0 + _BCSR_TILE_BLK < nb) ? (bi0 + _BCSR_TILE_BLK) : nb;
        const int64_t bj0 = J * _BCSR_TILE_BLK;
        const int64_t bj1 = (bj0 + _BCSR_TILE_BLK < nb) ? (bj0 + _BCSR_TILE_BLK) : nb;
        const int diag_sym = (sym_sq && I == J);

        int64_t r_bi[_BCSR_TILE_BLK], r_off[_BCSR_TILE_BLK + 1];
        int64_t c_bj[_BCSR_TILE_BLK], c_off[_BCSR_TILE_BLK + 1];
        int64_t nr = 0, nc = 0, m_act = 0, n_act = 0;
        for (int64_t bi = bi0; bi < bi1; bi++) {
            if (A->row_ptr[bi] < A->row_ptr[bi + 1]) {
                r_bi[nr] = bi;
                r_off[nr] = m_act;
                m_act += A->blk_dim[bi];
                nr++;
            }
        }
        r_off[nr] = m_act;
        if (sym_aa && diag_sym) {
            nc = nr;
            n_act = m_act;
            for (int64_t i = 0; i < nr; i++) {
                c_bj[i] = r_bi[i];
                c_off[i] = r_off[i];
            }
            c_off[nc] = n_act;
        } else {
            for (int64_t bj = bj0; bj < bj1; bj++) {
                if (!sym_aa || A->row_ptr[bj] < A->row_ptr[bj + 1]) {
                    c_bj[nc] = bj;
                    c_off[nc] = n_act;
                    n_act += A->blk_dim[bj];
                    nc++;
                }
            }
            c_off[nc] = n_act;
        }
        if (nr == 0 || nc == 0) {
            tile_cnt[t] = 0;
            continue;
        }
        const int use_dsyrk = (sym_aa && diag_sym && bl->dsyrk != NULL);
        for (int64_t k0 = 0; k0 < nk; k0 += _BCSR_KCHUNK_BLK) {
            const int64_t kc = (nk - k0 < _BCSR_KCHUNK_BLK) ? (nk - k0) : _BCSR_KCHUNK_BLK;
            int64_t k_off[_BCSR_KCHUNK_BLK + 1];
            int64_t k_act = 0;
            for (int64_t ki = 0; ki < kc; ki++) {
                k_off[ki] = k_act;
                k_act += A->blk_dim[klist[k0 + ki]];
            }
            k_off[kc] = k_act;
            const double beta = (k0 == 0) ? 0.0 : 1.0;
            bcsr_pack_row_panel(A, b_rscale, nr, r_bi, r_off, kc, klist + k0, k_off, k_act, a_tile);
            if (use_dsyrk) {
                bl->dsyrk(ROW_MAJOR, UPPER, NO_TRANS, m_act, k_act, alpha, a_tile, k_act, beta, c_tile, m_act);
            } else if (sym_aa && diag_sym) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_act, m_act, k_act, alpha, a_tile, k_act, a_tile, k_act,
                    beta, c_tile, m_act);
            } else if (sym_aa) {
                bcsr_pack_row_panel(A, NULL, nc, c_bj, c_off, kc, klist + k0, k_off, k_act, b_tile);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, m_act, n_act, k_act, alpha, a_tile, k_act, b_tile, k_act,
                    beta, c_tile, n_act);
            } else {
                bcsr_pack_col_panel(B, kc, klist + k0, k_off, nc, c_bj, c_off, n_act, b_tile);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, m_act, n_act, k_act, alpha, a_tile, k_act, b_tile, n_act,
                    beta, c_tile, n_act);
            }
        }
        bcsr_extract_tile_blocks(A, c_tile, n_act, nr, r_bi, r_off, nc, c_bj, c_off, diag_sym, use_dsyrk,
            tau_blk, tiles[t].b_off, tiles[t].v_off, u_bi, u_bj, u_frob, u_voff, u_data, &tile_cnt[t]);
    }

    if (use_nt > 1 && bl->set_threads)
        bl->set_threads(prev_bt);
}

static int bcsr_gemm_pack_tiles(int64_t n, int64_t nb, int64_t bs, const int64_t *blk_off, const int64_t *blk_dim,
    int sym_sq, int64_t nt, const _bcsr_tile *tiles, const int64_t *tile_cnt,
    const int64_t *u_bi, const int64_t *u_bj, const double *u_frob, const int64_t *u_voff,
    const double *u_data, int use_nt, int out_slot, gdft_bcsr *C_out) {
    int64_t *row_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    int64_t *row_cur = gdft_take((size_t)nb * sizeof(int64_t));
    if (!row_cnt || !row_cur)
        return -2;
    for (int64_t t = 0; t < nt; t++) {
        const int64_t b0 = tiles[t].b_off, cnt = tile_cnt[t];
        for (int64_t k = 0; k < cnt; k++) {
            const int64_t bi = u_bi[b0 + k], bj = u_bj[b0 + k];
            row_cnt[bi]++;
            if (sym_sq && bj > bi)
                row_cnt[bj]++;
        }
    }
    int64_t full_nnz = 0;
    for (int64_t bi = 0; bi < nb; bi++)
        full_nnz += row_cnt[bi];
    int64_t *src_voff = gdft_take((size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(int64_t));
    int64_t *src_col = gdft_take((size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(int64_t));
    double *src_frob = gdft_take((size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(double));
    unsigned char *src_tr = gdft_take((size_t)(full_nnz > 0 ? full_nnz : 1));
    int64_t *rp = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    if (!src_voff || !src_col || !src_frob || !src_tr || !rp)
        return -2;
    rp[0] = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        row_cur[bi] = rp[bi];
        rp[bi + 1] = rp[bi] + row_cnt[bi];
    }
    for (int64_t t = 0; t < nt; t++) {
        const int64_t b0 = tiles[t].b_off, cnt = tile_cnt[t];
        for (int64_t k = 0; k < cnt; k++) {
            const int64_t bi = u_bi[b0 + k], bj = u_bj[b0 + k];
            const int64_t vo = u_voff[b0 + k];
            const double fr = u_frob[b0 + k];
            const int64_t dst_p = row_cur[bi]++;
            src_col[dst_p] = bj;
            src_frob[dst_p] = fr;
            src_voff[dst_p] = vo;
            src_tr[dst_p] = 0;
            if (sym_sq && bj > bi) {
                const int64_t mp = row_cur[bj]++;
                src_col[mp] = bi;
                src_frob[mp] = fr;
                src_voff[mp] = vo;
                src_tr[mp] = 1;
            }
        }
    }
    int64_t full_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = blk_dim[bi];
        for (int64_t p = rp[bi]; p < rp[bi + 1]; p++)
            full_vals += rm * blk_dim[src_col[p]];
    }
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(full_nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(full_nnz > 0 ? full_nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(full_vals > 0 ? full_vals : 1) * sizeof(double);
    const size_t cap = (size_t)(n * n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)bcsr_scr_alloc(out_slot, s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, cap);
    if (!buf)
        return -2;
    size_t off = 0;
    C_out->n = n;
    C_out->nblk = nb;
    C_out->blk_sz = bs;
    C_out->nnz_blk = full_nnz;
    C_out->blk_off = (int64_t *)(buf + off); off += s_bo;
    C_out->blk_dim = (int64_t *)(buf + off); off += s_bd;
    C_out->row_ptr = (int64_t *)(buf + off); off += s_rp;
    C_out->col_idx = (int64_t *)(buf + off); off += s_ci;
    C_out->val_off = (int64_t *)(buf + off); off += s_vo;
    C_out->frob = (double *)(buf + off); off += s_fr;
    C_out->data = (double *)(buf + off);
    memcpy(C_out->blk_off, blk_off, s_bo);
    memcpy(C_out->blk_dim, blk_dim, s_bd);
    memcpy(C_out->row_ptr, rp, s_rp);
    if (full_nnz > 0) {
        memcpy(C_out->col_idx, src_col, (size_t)full_nnz * sizeof(int64_t));
        memcpy(C_out->frob, src_frob, (size_t)full_nnz * sizeof(double));
    }
    int64_t voff = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = blk_dim[bi];
        for (int64_t p = rp[bi]; p < rp[bi + 1]; p++) {
            C_out->val_off[p] = voff;
            voff += rm * blk_dim[src_col[p]];
        }
    }
    C_out->val_off[full_nnz] = voff;

    (void)use_nt;
    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt)
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = blk_dim[bi];
        for (int64_t p = C_out->row_ptr[bi]; p < C_out->row_ptr[bi + 1]; p++) {
            const int64_t cm = blk_dim[C_out->col_idx[p]];
            const double *src = u_data + src_voff[p];
            double *dst = C_out->data + C_out->val_off[p];
            if (!src_tr[p])
                memcpy(dst, src, (size_t)(rm * cm) * sizeof(double));
            else
                bcsr_blk_transpose(src, dst, cm, rm);
        }
    }
    return 0;
}

typedef enum {
    BCSR_GEMM_GENERAL = 0,
    BCSR_GEMM_SYM_SQ = 1
} bcsr_gemm_mode;

static int bcsr_gemm_slot_run(const gdft_blas *bl, const gdft_bcsr *A, const gdft_bcsr *B, const double *b_rscale,
    double alpha, double tau_blk, bcsr_gemm_mode mode, int out_slot, int scratch_u_slot, int scratch_panel_slot,
    gdft_bcsr *C_out, int nthreads) {
    GDFT_SPAN_STAGE(sp_bg, "bcsr", "gemm_slot");
    if (!bl || !bl->dgemm || !A || !B || !C_out)
        return -1;
    const int sym_sq = (mode == BCSR_GEMM_SYM_SQ);
    const int64_t nb = A->nblk, bs = A->blk_sz;
    const int64_t nsb = (nb + _BCSR_TILE_BLK - 1) / _BCSR_TILE_BLK;
    const int sym_aa = (sym_sq && A == B && !b_rscale);
    const gdft_mark mk = gdft_arena_mark();
    double *b_rmax = NULL;
    if (b_rscale) {
        b_rmax = gdft_take((size_t)nb * sizeof(double));
        if (!b_rmax) {
            gdft_arena_free(mk);
            return -2;
        }
        for (int64_t bk = 0; bk < nb; bk++) {
            const int64_t k0 = B->blk_off[bk], km = B->blk_dim[bk];
            double mx = 0.0;
            for (int64_t r = 0; r < km; r++) {
                const double v = fabs(b_rscale[k0 + r]);
                if (v > mx) mx = v;
            }
            b_rmax[bk] = mx;
        }
    }
    double *a_sb = gdft_take((size_t)(nsb * nb) * sizeof(double));
    double *b_sb = sym_aa ? a_sb : gdft_take((size_t)(nsb * nb) * sizeof(double));
    _bcsr_tile *tiles = gdft_take((size_t)(nsb * nsb) * sizeof(_bcsr_tile));
    if (!a_sb || !b_sb || !tiles) {
        gdft_arena_free(mk);
        return -2;
    }
    bcsr_sb_fmax(A, b_rmax, 0, nsb, a_sb);
    if (!sym_aa)
        bcsr_sb_fmax(B, NULL, 1, nsb, b_sb);
    int64_t ub_blk = 0, ub_val = 0;
    const int64_t nt = bcsr_gemm_build_tiles(A, a_sb, b_sb, fabs(alpha), tau_blk, sym_sq, nsb, tiles,
        &ub_blk, &ub_val);

    int use_nt = (nthreads > 0) ? nthreads : _bcsr_max_thr();
    if (use_nt > (int)(nt > 0 ? nt : 1))
        use_nt = (int)(nt > 0 ? nt : 1);

    int64_t *sched = gdft_take((size_t)(nt > 0 ? nt : 1) * sizeof(int64_t));
    int64_t *tile_cnt = gdft_take_zeros((size_t)(nt > 0 ? nt : 1) * sizeof(int64_t));
    int64_t *t_klist = gdft_take((size_t)use_nt * (size_t)nb * sizeof(int64_t));
    int64_t *u_bi = gdft_take((size_t)(ub_blk > 0 ? ub_blk : 1) * sizeof(int64_t));
    int64_t *u_bj = gdft_take((size_t)(ub_blk > 0 ? ub_blk : 1) * sizeof(int64_t));
    double *u_frob = gdft_take((size_t)(ub_blk > 0 ? ub_blk : 1) * sizeof(double));
    int64_t *u_voff = gdft_take((size_t)(ub_blk > 0 ? ub_blk : 1) * sizeof(int64_t));
    const size_t u_cap = (size_t)(sym_sq ? ((A->n * A->n) / 2 + A->n * _BCSR_TILE_BLK * bs) : (A->n * A->n))
        * sizeof(double);
    double *u_data = (double *)bcsr_scr_alloc(scratch_u_slot, (size_t)(ub_val > 0 ? ub_val : 1) * sizeof(double), u_cap);
    const int64_t max_m = _BCSR_TILE_BLK * bs, max_k = _BCSR_KCHUNK_BLK * bs;
    double *t_panel = (double *)gdft_scr(scratch_panel_slot,
        (size_t)use_nt * (size_t)(max_m * max_m + 2 * max_m * max_k) * sizeof(double));
    if (!sched || !tile_cnt || !t_klist || !u_bi || !u_bj || !u_frob || !u_voff || !u_data || !t_panel) {
        gdft_arena_free(mk);
        return -2;
    }

    int64_t sw = 0;
    for (int64_t t = 0; t < nt; t++)
        if (!sym_sq || tiles[t].I != tiles[t].J)
            sched[sw++] = t;
    for (int64_t t = 0; t < nt; t++)
        if (sym_sq && tiles[t].I == tiles[t].J)
            sched[sw++] = t;

    if (nt > 0) {
        bcsr_gemm_numeric_tiles(bl, A, B, b_rscale, a_sb, b_sb, alpha, tau_blk, sym_sq, sym_aa, use_nt,
            nt, tiles, sched, t_klist, t_panel, tile_cnt, u_bi, u_bj, u_frob, u_voff, u_data);
    }

    int64_t *a_bo = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *a_bd = gdft_take((size_t)nb * sizeof(int64_t));
    if (!a_bo || !a_bd) {
        gdft_arena_free(mk);
        return -2;
    }
    memcpy(a_bo, A->blk_off, (size_t)(nb + 1) * sizeof(int64_t));
    memcpy(a_bd, A->blk_dim, (size_t)nb * sizeof(int64_t));
    int pack_nt = (nthreads > 0) ? nthreads : _bcsr_max_thr();
    if (pack_nt > (int)nb)
        pack_nt = (int)(nb > 0 ? nb : 1);
    const int rc = bcsr_gemm_pack_tiles(A->n, nb, bs, a_bo, a_bd, sym_sq, nt, tiles, tile_cnt,
        u_bi, u_bj, u_frob, u_voff, u_data, pack_nt, out_slot, C_out);
    gdft_arena_free(mk);
    return rc;
}

int gdft_bcsr_gemm_slot(const gdft_blas *bl, const gdft_bcsr *A, const gdft_bcsr *B, const double *b_rscale,
    double alpha, double tau_blk, int sym_sq, int out_slot, int scratch_u_slot, int scratch_panel_slot,
    gdft_bcsr *C_out) {
    return bcsr_gemm_slot_run(bl, A, B, b_rscale, alpha, tau_blk,
        sym_sq ? BCSR_GEMM_SYM_SQ : BCSR_GEMM_GENERAL, out_slot, scratch_u_slot,
        scratch_panel_slot, C_out, _bcsr_max_thr());
}

int gdft_bcsr_syrk_slot(const gdft_blas *bl, const gdft_bcsr *A, double alpha, double tau_blk,
    int out_slot, int scratch_u_slot, int scratch_panel_slot, gdft_bcsr *C_out, int nthreads) {
    return bcsr_gemm_slot_run(bl, A, A, NULL, alpha, tau_blk, BCSR_GEMM_SYM_SQ, out_slot, scratch_u_slot,
        scratch_panel_slot, C_out, nthreads);
}

static int bcsr_axpy_diag_slot(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B,
    double diag_add, double tau_blk, int out_slot, int scratch_u_slot, gdft_bcsr *C_out) {
    if (!A || !B || !C_out)
        return -1;
    const int64_t nb = A->nblk;
    const int add_diag = (diag_add != 0.0);
    const gdft_mark mk = gdft_arena_mark();
    int64_t *row_ptr_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *row_voff_ub = gdft_take((size_t)(nb + 1) * sizeof(int64_t));
    int64_t *row_cnt = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    int64_t *row_vals = gdft_take_zeros((size_t)nb * sizeof(int64_t));
    if (!row_ptr_ub || !row_voff_ub || !row_cnt || !row_vals) {
        gdft_arena_free(mk);
        return -2;
    }
    int64_t ub_nnz = 0, ub_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        row_ptr_ub[bi] = ub_nnz;
        row_voff_ub[bi] = ub_vals;
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        int seen_diag = 0;
        while (pa < ea || pb < eb) {
            int64_t bj;
            if (pa < ea && (pb >= eb || A->col_idx[pa] < B->col_idx[pb]))
                bj = A->col_idx[pa++];
            else if (pb < eb && (pa >= ea || B->col_idx[pb] < A->col_idx[pa]))
                bj = B->col_idx[pb++];
            else {
                bj = A->col_idx[pa++];
                pb++;
            }
            if (bj == bi) seen_diag = 1;
            ub_nnz++;
            ub_vals += rm * A->blk_dim[bj];
        }
        if (add_diag && !seen_diag) {
            ub_nnz++;
            ub_vals += rm * rm;
        }
    }
    row_ptr_ub[nb] = ub_nnz;
    row_voff_ub[nb] = ub_vals;

    const int alias = (scratch_u_slot != out_slot);
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(ub_nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(ub_vals > 0 ? ub_vals : 1) * sizeof(double);
    const size_t cap = (size_t)(A->n * A->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    const int dst_slot = alias ? scratch_u_slot : out_slot;
    unsigned char *buf = (unsigned char *)bcsr_scr_alloc(dst_slot, s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, cap);
    if (!buf) {
        gdft_arena_free(mk);
        return -2;
    }
    gdft_bcsr tmp;
    size_t off = 0;
    tmp.n = A->n;
    tmp.nblk = nb;
    tmp.blk_sz = A->blk_sz;
    tmp.blk_off = (int64_t *)(buf + off); off += s_bo;
    tmp.blk_dim = (int64_t *)(buf + off); off += s_bd;
    tmp.row_ptr = (int64_t *)(buf + off); off += s_rp;
    tmp.col_idx = (int64_t *)(buf + off); off += s_ci;
    tmp.val_off = (int64_t *)(buf + off); off += s_vo;
    tmp.frob = (double *)(buf + off); off += s_fr;
    tmp.data = (double *)(buf + off);
    memcpy(tmp.blk_off, A->blk_off, s_bo);
    memcpy(tmp.blk_dim, A->blk_dim, s_bd);

    int use_nt = _bcsr_max_thr();
    if (use_nt > (int)nb) use_nt = (int)(nb > 0 ? nb : 1);
    #pragma omp parallel for schedule(dynamic, 1) num_threads(use_nt)
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = A->blk_dim[bi];
        const int64_t p0 = row_ptr_ub[bi], v0 = row_voff_ub[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        int64_t w = 0, vo = 0;
        int diag_done = !add_diag;
        while (pa < ea || pb < eb || !diag_done) {
            int64_t bj = nb;
            if (pa < ea && A->col_idx[pa] < bj) bj = A->col_idx[pa];
            if (pb < eb && B->col_idx[pb] < bj) bj = B->col_idx[pb];
            if (!diag_done && bi < bj) bj = bi;
            const double *sa = NULL, *sb = NULL;
            if (pa < ea && A->col_idx[pa] == bj) sa = A->data + A->val_off[pa++];
            if (pb < eb && B->col_idx[pb] == bj) sb = B->data + B->val_off[pb++];
            const int is_diag = (bj == bi && add_diag);
            if (bj == bi) diag_done = 1;
            const int64_t cm = A->blk_dim[bj];
            const int64_t cnt = rm * cm;
            double *dst = tmp.data + v0 + vo;
            double s2 = 0.0;
            if (sa && sb) {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = alpha * sa[k] + beta * sb[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            } else if (sa) {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = alpha * sa[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            } else if (sb) {
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = beta * sb[k];
                    dst[k] = v;
                    s2 += v * v;
                }
            } else {
                memset(dst, 0, (size_t)cnt * sizeof(double));
            }
            if (is_diag) {
                s2 = 0.0;
                for (int64_t r = 0; r < rm; r++)
                    dst[r * cm + r] += diag_add;
                for (int64_t k = 0; k < cnt; k++)
                    s2 += dst[k] * dst[k];
            }
            const double fn = sqrt(s2);
            if (fn >= tau_blk) {
                tmp.col_idx[p0 + w] = bj;
                tmp.frob[p0 + w] = fn;
                tmp.val_off[p0 + w] = v0 + vo;
                vo += cnt;
                w++;
            }
        }
        row_cnt[bi] = w;
        row_vals[bi] = vo;
    }

    int64_t tot_nnz = 0, tot_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        tot_nnz += row_cnt[bi];
        tot_vals += row_vals[bi];
    }
    if (tot_nnz == ub_nnz) {
        memcpy(tmp.row_ptr, row_ptr_ub, (size_t)(nb + 1) * sizeof(int64_t));
        tmp.val_off[tot_nnz] = tot_vals;
        tmp.nnz_blk = tot_nnz;
    } else {
        int64_t w = 0, vo = 0;
        for (int64_t bi = 0; bi < nb; bi++) {
            tmp.row_ptr[bi] = w;
            const int64_t cnt = row_cnt[bi];
            const int64_t sp = row_ptr_ub[bi], sv = row_voff_ub[bi];
            if (cnt > 0) {
                if (w != sp) {
                    memmove(tmp.col_idx + w, tmp.col_idx + sp, (size_t)cnt * sizeof(int64_t));
                    memmove(tmp.frob + w, tmp.frob + sp, (size_t)cnt * sizeof(double));
                }
                if (vo != sv)
                    memmove(tmp.data + vo, tmp.data + sv, (size_t)row_vals[bi] * sizeof(double));
                int64_t cur_v = vo;
                const int64_t rm = A->blk_dim[bi];
                for (int64_t k = 0; k < cnt; k++) {
                    tmp.val_off[w + k] = cur_v;
                    cur_v += rm * A->blk_dim[tmp.col_idx[w + k]];
                }
                w += cnt;
                vo += row_vals[bi];
            }
        }
        tmp.row_ptr[nb] = w;
        tmp.val_off[w] = vo;
        tmp.nnz_blk = w;
    }
    int rc = 0;
    if (alias)
        rc = gdft_bcsr_save(&tmp, out_slot, C_out);
    else
        *C_out = tmp;
    gdft_arena_free(mk);
    return rc;
}

int gdft_bcsr_axpy_slot(double alpha, const gdft_bcsr *A, double beta, const gdft_bcsr *B, double tau_blk,
    int out_slot, int scratch_u_slot, gdft_bcsr *C_out) {
    return bcsr_axpy_diag_slot(alpha, A, beta, B, 0.0, tau_blk, out_slot, scratch_u_slot, C_out);
}
int gdft_bcsr_add_sym_slot(const gdft_bcsr *H0, const gdft_bcsr *A, double tau_blk, int out_slot, gdft_bcsr *F_out) {
    if (!H0 || !A || !F_out)
        return -1;
    const int64_t nb = H0->nblk, bs = H0->blk_sz;
    const gdft_mark mk = gdft_arena_mark();
    unsigned char *mask = gdft_take_zeros((size_t)(nb * nb));
    if (!mask) {
        gdft_arena_free(mk);
        return -2;
    }
    for (int64_t bi = 0; bi < nb; bi++) {
        for (int64_t p = H0->row_ptr[bi]; p < H0->row_ptr[bi + 1]; p++)
            mask[bi * nb + H0->col_idx[p]] = 1;
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            mask[bi * nb + bj] = 1;
            mask[bj * nb + bi] = 1;
        }
    }
    int64_t ub_nnz = 0, ub_vals = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        const int64_t rm = H0->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            if (mask[bi * nb + bj]) {
                ub_nnz++;
                ub_vals += rm * H0->blk_dim[bj];
            }
        }
    }
    const size_t s_bo = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_bd = (size_t)nb * sizeof(int64_t);
    const size_t s_rp = (size_t)(nb + 1) * sizeof(int64_t);
    const size_t s_ci = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(int64_t);
    const size_t s_vo = (size_t)(ub_nnz + 1) * sizeof(int64_t);
    const size_t s_fr = (size_t)(ub_nnz > 0 ? ub_nnz : 1) * sizeof(double);
    const size_t s_da = (size_t)(ub_vals > 0 ? ub_vals : 1) * sizeof(double);
    const size_t f_cap = (size_t)(H0->n * H0->n) * sizeof(double) + (size_t)(nb * nb) * 24 + 4096;
    unsigned char *buf = (unsigned char *)bcsr_scr_alloc(out_slot, s_bo + s_bd + s_rp + s_ci + s_vo + s_fr + s_da, f_cap);
    if (!buf) {
        gdft_arena_free(mk);
        return -2;
    }
    size_t off = 0;
    F_out->n = H0->n;
    F_out->nblk = nb;
    F_out->blk_sz = bs;
    F_out->blk_off = (int64_t *)(buf + off); off += s_bo;
    F_out->blk_dim = (int64_t *)(buf + off); off += s_bd;
    F_out->row_ptr = (int64_t *)(buf + off); off += s_rp;
    F_out->col_idx = (int64_t *)(buf + off); off += s_ci;
    F_out->val_off = (int64_t *)(buf + off); off += s_vo;
    F_out->frob = (double *)(buf + off); off += s_fr;
    F_out->data = (double *)(buf + off);
    memcpy(F_out->blk_off, H0->blk_off, s_bo);
    memcpy(F_out->blk_dim, H0->blk_dim, s_bd);

    int64_t w = 0, vo = 0;
    for (int64_t bi = 0; bi < nb; bi++) {
        F_out->row_ptr[bi] = w;
        const int64_t rm = H0->blk_dim[bi];
        for (int64_t bj = 0; bj < nb; bj++) {
            if (!mask[bi * nb + bj])
                continue;
            const int64_t cm = H0->blk_dim[bj];
            const double *hb = gdft_bcsr_find_blk(H0, bi, bj);
            const double *ab = gdft_bcsr_find_blk(A, bi, bj);
            const double *atb = gdft_bcsr_find_blk(A, bj, bi);
            double *dst = F_out->data + vo;
            double s2 = 0.0;
            for (int64_t r = 0; r < rm; r++) {
                for (int64_t c = 0; c < cm; c++) {
                    double v = hb ? hb[r * cm + c] : 0.0;
                    if (ab) v += ab[r * cm + c];
                    if (atb) v += atb[c * rm + r];
                    dst[r * cm + c] = v;
                    s2 += v * v;
                }
            }
            const double fn = sqrt(s2);
            if (fn >= tau_blk) {
                F_out->col_idx[w] = bj;
                F_out->frob[w] = fn;
                F_out->val_off[w] = vo;
                vo += rm * cm;
                w++;
            }
        }
    }
    F_out->row_ptr[nb] = w;
    F_out->val_off[w] = vo;
    F_out->nnz_blk = w;
    gdft_arena_free(mk);
    return 0;
}

const double *gdft_bcsr_find_blk(const gdft_bcsr *A, int64_t bi, int64_t bj) {
    int64_t lo = A->row_ptr[bi], hi = A->row_ptr[bi + 1] - 1;
    while (lo <= hi) {
        const int64_t mid = (lo + hi) >> 1;
        const int64_t col = A->col_idx[mid];
        if (col == bj)
            return A->data + A->val_off[mid];
        if (col < bj)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return NULL;
}

double gdft_bcsr_get(const gdft_bcsr *A, int64_t i, int64_t j) {
    const int64_t bs = A->blk_sz;
    const int64_t bi = i / bs, bj = j / bs;
    const double *blk = gdft_bcsr_find_blk(A, bi, bj);
    if (!blk)
        return 0.0;
    const int64_t cm = A->blk_dim[bj];
    return blk[(i - bi * bs) * cm + (j - bj * bs)];
}

int gdft_bcsr_diag_prod(const gdft_bcsr *X, const gdft_bcsr *B, double scale, double *diag) {
    if (!X || !B || !diag)
        return -1;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bi = 0; bi < X->nblk; bi++) {
        const int64_t r0 = X->blk_off[bi];
        const int64_t rm = X->blk_dim[bi];
        for (int64_t px = X->row_ptr[bi]; px < X->row_ptr[bi + 1]; px++) {
            const int64_t bk = X->col_idx[px];
            const double *bb = gdft_bcsr_find_blk(B, bk, bi);
            if (!bb)
                continue;
            const int64_t km = X->blk_dim[bk];
            const double *xb = X->data + X->val_off[px];
            for (int64_t r = 0; r < rm; r++) {
                double s = 0.0;
                const double *xr = xb + r * km;
                for (int64_t k = 0; k < km; k++)
                    s += xr[k] * bb[k * rm + r];
                diag[r0 + r] += scale * s;
            }
        }
    }
    return 0;
}

void gdft_bcsr_matvec(const gdft_bcsr *A, const double *x, double *y) {
    #pragma omp parallel for schedule(dynamic, 1)
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        memset(y + A->blk_off[bi], 0, (size_t)A->blk_dim[bi] * sizeof(double));
        const int64_t r0 = A->blk_off[bi], rm = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t c0 = A->blk_off[bj], cm = A->blk_dim[bj];
            const double *blk = A->data + A->val_off[p];
            const double *xc = x + c0;
            for (int64_t r = 0; r < rm; r++) {
                double sum = 0.0;
                const double *row = blk + r * cm;
                for (int64_t c = 0; c < cm; c++)
                    sum += row[c] * xc[c];
                y[r0 + r] += sum;
            }
        }
    }
}

void gdft_bcsr_spec_bounds(const gdft_blas *bl, const gdft_bcsr *A, int lanczos_k, double lanczos_tol,
    double lanczos_pad, double *emin_out, double *emax_out) {
    double gmin = 0.0, gmax = 1.0;
    gdft_bcsr_gershgorin(A, &gmin, &gmax);
    const int64_t n = A->n;
    const int64_t k_req = (lanczos_k > 0) ? (int64_t)lanczos_k : GDFT_BCSR_DEF_LANCZOS_K;
    const int64_t kmax = (n < k_req) ? n : k_req;
    const double ltol = (lanczos_tol > 0.0) ? lanczos_tol : GDFT_BCSR_DEF_LANCZOS_TOL;
    const double lpad = (lanczos_pad > 0.0) ? lanczos_pad : GDFT_BCSR_DEF_LANCZOS_PAD;
    if (kmax < 2) {
        *emin_out = gmin;
        *emax_out = gmax;
        return;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *v0 = gdft_take_zeros((size_t)n * sizeof(double));
    double *v1 = gdft_take((size_t)n * sizeof(double));
    double *w = gdft_take((size_t)n * sizeof(double));
    double *T = gdft_take_zeros((size_t)(kmax * kmax) * sizeof(double));
    double *evals = gdft_take((size_t)kmax * sizeof(double));
    if (!v0 || !v1 || !w || !T || !evals) {
        gdft_arena_free(mk);
        *emin_out = gmin;
        *emax_out = gmax;
        return;
    }
    double nrm = 0.0;
    for (int64_t i = 0; i < n; i++) {
        v1[i] = sin(1.61803398875 * (double)(i + 1)) + 0.5 * cos(2.71828182846 * (double)(i + 1));
        nrm += v1[i] * v1[i];
    }
    nrm = (nrm > 1e-30) ? (1.0 / sqrt(nrm)) : 1.0;
    for (int64_t i = 0; i < n; i++)
        v1[i] *= nrm;
    double beta = 0.0;
    int64_t k_act = 0;
    for (int64_t k = 0; k < kmax; k++) {
        gdft_bcsr_matvec(A, v1, w);
        double alpha = 0.0;
        for (int64_t i = 0; i < n; i++)
            alpha += v1[i] * w[i];
        T[k * kmax + k] = alpha;
        if (k > 0) {
            T[k * kmax + (k - 1)] = beta;
            T[(k - 1) * kmax + k] = beta;
        }
        k_act = k + 1;
        if (k + 1 == kmax)
            break;
        double b2 = 0.0;
        for (int64_t i = 0; i < n; i++) {
            const double wi = w[i] - alpha * v1[i] - beta * v0[i];
            w[i] = wi;
            b2 += wi * wi;
        }
        beta = sqrt(b2);
        if (beta < ltol)
            break;
        const double inv_b = 1.0 / beta;
        for (int64_t i = 0; i < n; i++) {
            v0[i] = v1[i];
            v1[i] = w[i] * inv_b;
        }
    }
    if (k_act < kmax) {
        for (int64_t i = 0; i < k_act; i++)
            for (int64_t j = 0; j < k_act; j++)
                T[i * k_act + j] = T[i * kmax + j];
    }
    if (gdft_eigh(bl, k_act, T, evals) == 0) {
        const double span = (evals[k_act - 1] - evals[0]) > 1e-6 ? (evals[k_act - 1] - evals[0]) : 1.0;
        const double pad = lpad * span + beta * 0.25;
        double lo = evals[0] - pad;
        double hi = evals[k_act - 1] + pad;
        if (lo < gmin) lo = gmin;
        if (hi > gmax) hi = gmax;
        *emin_out = lo;
        *emax_out = hi;
    } else {
        *emin_out = gmin;
        *emax_out = gmax;
    }
    gdft_arena_free(mk);
}

int gdft_bcsr_sinvhalf_slot(const gdft_blas *bl, const gdft_bcsr *S, const gdft_bcsr_solv_cfg *cfg,
    int slot_z, int slot_y, int slot_t, gdft_bcsr *Z_out) {
    GDFT_SPAN_STAGE(sp_inv, "bcsr", "sinvhalf_slot");
    if (!bl || !S || !Z_out || S->n <= 0)
        return -1;
    gdft_bcsr_solv_cfg dc;
    if (!cfg) {
        gdft_bcsr_solv_cfg_init(&dc);
        cfg = &dc;
    }
    const double tau = cfg->tau_blk;
    const double tol = cfg->ns_tol;
    const int max_iter = cfg->ns_maxit;
    double emin = 0.0, emax = 1.0;
    gdft_bcsr_spec_bounds(bl, S, cfg->lanczos_k, cfg->lanczos_tol, cfg->lanczos_pad, &emin, &emax);
    const double alpha = (emax > cfg->lanczos_tol) ? (cfg->ns_damp / emax) : 1.0;

    gdft_bcsr Y, T, TY;
    {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr I_mat, Z0, Y0;
        if (gdft_bcsr_eye(S->n, S->blk_sz, 1.0, &I_mat) != 0
            || gdft_bcsr_eye(S->n, S->blk_sz, sqrt(alpha), &Z0) != 0
            || gdft_bcsr_axpy(alpha, S, 0.0, &I_mat, tau, &Y0) != 0
            || gdft_bcsr_save(&Z0, slot_z, Z_out) != 0
            || gdft_bcsr_save(&Y0, slot_y, &Y) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
    }

    for (int it = 0; it < max_iter; it++) {
        {
            const gdft_mark mk = gdft_arena_mark();
            double mx = 0.0;
            for (int64_t bi = 0; bi < Y.nblk; bi++) {
                const int64_t rm = Y.blk_dim[bi];
                for (int64_t p = Y.row_ptr[bi]; p < Y.row_ptr[bi + 1]; p++) {
                    const int64_t bj = Y.col_idx[p];
                    const int64_t cm = Y.blk_dim[bj];
                    const double *yb = Y.data + Y.val_off[p];
                    for (int64_t r = 0; r < rm; r++) {
                        for (int64_t c = 0; c < cm; c++) {
                            const double v = fabs(yb[r * cm + c] - ((bi == bj && r == c) ? 1.0 : 0.0));
                            if (v > mx) mx = v;
                        }
                    }
                }
            }
            if (mx < tol) {
                gdft_arena_free(mk);
                return 0;
            }
            gdft_bcsr I_mat;
            if (gdft_bcsr_eye(S->n, S->blk_sz, 1.0, &I_mat) != 0
                || gdft_bcsr_axpy_slot(1.5, &I_mat, -0.5, &Y, tau, slot_t, cfg->slot_u, &T) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        if (it == 0) {
            if (bcsr_axpy_diag_slot(sqrt(alpha), &T, 0.0, &T, 0.0, tau, slot_z, cfg->slot_u, Z_out) != 0)
                return -2;
        } else {
            if (gdft_bcsr_gemm_slot(bl, Z_out, &T, NULL, 1.0, tau, 1, slot_z, cfg->slot_u, cfg->slot_panel, Z_out) != 0)
                return -2;
        }
        if (gdft_bcsr_syrk_slot(bl, &T, 1.0, tau, slot_t, cfg->slot_u, cfg->slot_panel, &TY, 0) != 0
            || gdft_bcsr_gemm_slot(bl, &Y, &TY, NULL, 1.0, tau, 1, slot_y, cfg->slot_u, cfg->slot_panel, &Y) != 0)
            return -2;
    }
    return 0;
}

static double bcsr_max_diff(const gdft_bcsr *A, const gdft_bcsr *B) {
    double mx = 0.0;
    #pragma omp parallel for schedule(dynamic, 1) reduction(max:mx)
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        int64_t pa = A->row_ptr[bi], ea = A->row_ptr[bi + 1];
        int64_t pb = B->row_ptr[bi], eb = B->row_ptr[bi + 1];
        while (pa < ea || pb < eb) {
            if (pa < ea && (pb >= eb || A->col_idx[pa] < B->col_idx[pb])) {
                const int64_t cnt = rm * A->blk_dim[A->col_idx[pa]];
                const double *sa = A->data + A->val_off[pa++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sa[k]);
                    if (v > mx) mx = v;
                }
            } else if (pb < eb && (pa >= ea || B->col_idx[pb] < A->col_idx[pa])) {
                const int64_t cnt = rm * B->blk_dim[B->col_idx[pb]];
                const double *sb = B->data + B->val_off[pb++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sb[k]);
                    if (v > mx) mx = v;
                }
            } else {
                const int64_t cnt = rm * A->blk_dim[A->col_idx[pa]];
                const double *sa = A->data + A->val_off[pa++];
                const double *sb = B->data + B->val_off[pb++];
                for (int64_t k = 0; k < cnt; k++) {
                    const double v = fabs(sa[k] - sb[k]);
                    if (v > mx) mx = v;
                }
            }
        }
    }
    return mx;
}

static int bcsr_has_diag(const gdft_bcsr *A) {
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        int found = 0;
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            if (A->col_idx[p] == bi) {
                found = 1;
                break;
            }
        }
        if (!found)
            return 0;
    }
    return 1;
}

static void bcsr_scale_diag(gdft_bcsr *A, double scale, double diag_add) {
    const double abs_s = fabs(scale);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int64_t bi = 0; bi < A->nblk; bi++) {
        const int64_t rm = A->blk_dim[bi];
        for (int64_t p = A->row_ptr[bi]; p < A->row_ptr[bi + 1]; p++) {
            const int64_t bj = A->col_idx[p];
            const int64_t cm = A->blk_dim[bj];
            double *d = A->data + A->val_off[p];
            if (bi == bj) {
                double s2 = 0.0;
                for (int64_t r = 0; r < rm; r++) {
                    double *dr = d + r * cm;
                    for (int64_t c = 0; c < cm; c++) {
                        const double v = dr[c] * scale + ((r == c) ? diag_add : 0.0);
                        dr[c] = v;
                        s2 += v * v;
                    }
                }
                A->frob[p] = sqrt(s2);
            } else {
                const int64_t cnt = rm * cm;
                for (int64_t k = 0; k < cnt; k++)
                    d[k] *= scale;
                A->frob[p] *= abs_s;
            }
        }
    }
}

static double bcsr_proj_lanczos_max(const gdft_blas *bl, const gdft_bcsr *F_orth, const gdft_bcsr *P,
    double shift_e, double sign_f, int occ_proj, int kmax, double ltol, double *buf) {
    const int64_t n = P->n;
    double *q0 = buf, *q1 = buf + n, *w = buf + 2 * n, *px = buf + 3 * n;
    for (int64_t i = 0; i < n; i++)
        w[i] = sin(0.731 * (double)(i + 1) + (occ_proj ? 0.37 : 1.19));
    gdft_bcsr_matvec(P, w, q1);
    if (!occ_proj) {
        for (int64_t i = 0; i < n; i++)
            q1[i] = w[i] - q1[i];
    }
    double nrm = 0.0;
    for (int64_t i = 0; i < n; i++)
        nrm += q1[i] * q1[i];
    nrm = sqrt(nrm);
    if (nrm < ltol)
        return 0.0;
    for (int64_t i = 0; i < n; i++) {
        q1[i] /= nrm;
        q0[i] = 0.0;
    }
    double alpha[16], beta[16];
    if (kmax < 1) kmax = 1;
    if (kmax > 16) kmax = 16;
    int m = 0;
    double b_prev = 0.0;
    for (int j = 0; j < kmax; j++) {
        gdft_bcsr_matvec(F_orth, q1, px);
        for (int64_t i = 0; i < n; i++)
            px[i] = sign_f * (px[i] - shift_e * q1[i]);
        gdft_bcsr_matvec(P, px, w);
        if (!occ_proj) {
            for (int64_t i = 0; i < n; i++)
                w[i] = px[i] - w[i];
        }
        double aj = 0.0;
        for (int64_t i = 0; i < n; i++)
            aj += q1[i] * w[i];
        alpha[j] = aj;
        for (int64_t i = 0; i < n; i++)
            w[i] -= aj * q1[i] + b_prev * q0[i];
        double bj = 0.0;
        for (int64_t i = 0; i < n; i++)
            bj += w[i] * w[i];
        bj = sqrt(bj);
        beta[j] = bj;
        m = j + 1;
        if (bj < ltol)
            break;
        for (int64_t i = 0; i < n; i++) {
            q0[i] = q1[i];
            q1[i] = w[i] / bj;
        }
        b_prev = bj;
    }
    double T[16 * 16], ev[16];
    memset(T, 0, (size_t)(m * m) * sizeof(double));
    for (int j = 0; j < m; j++) {
        T[j * m + j] = alpha[j];
        if (j + 1 < m) {
            T[j * m + (j + 1)] = beta[j];
            T[(j + 1) * m + j] = beta[j];
        }
    }
    if (gdft_eigh(bl, m, T, ev) != 0)
        return 0.0;
    return ev[m - 1];
}

void gdft_bcsr_hl_bounds(const gdft_blas *bl, const gdft_bcsr *F_orth, const gdft_bcsr *P,
    double emin, double emax, int kmax, double ltol,
    double *e_lumo_out, double *e_homo_out, int *have_hl_out) {
    if (!have_hl_out)
        return;
    *have_hl_out = 0;
    if (!bl || !F_orth || !P || !e_lumo_out || !e_homo_out || P->n <= 0 || emax <= emin)
        return;
    const int64_t n = P->n;
    const gdft_mark mk = gdft_arena_mark();
    double *buf = gdft_take((size_t)(4 * n) * sizeof(double));
    if (!buf) {
        gdft_arena_free(mk);
        return;
    }
    const double l_occ = bcsr_proj_lanczos_max(bl, F_orth, P, emin, 1.0, 1, kmax, ltol, buf);
    const double l_vir = bcsr_proj_lanczos_max(bl, F_orth, P, emax, -1.0, 0, kmax, ltol, buf);
    gdft_arena_free(mk);
    const double eh = emin + l_occ;
    const double el = emax - l_vir;
    if (eh > emin && el < emax && eh < el) {
        *e_homo_out = eh;
        *e_lumo_out = el;
        *have_hl_out = 1;
    }
}

int gdft_bcsr_sp2_acc_slot(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out,
    double *emin_io, double *emax_io, double e_lumo, double e_homo, int have_hl) {
    GDFT_SPAN_STAGE(sp_sp2, "bcsr", "sp2_slot");
    if (!bl || !F_orth || !P_out || F_orth->n <= 0)
        return -1;
    gdft_bcsr_solv_cfg dc;
    if (!cfg) {
        gdft_bcsr_solv_cfg_init(&dc);
        cfg = &dc;
    }
    const double tau = cfg->tau_blk;
    const double use_tol = (tol > 0.0) ? tol : cfg->sp2_tol;
    const double tr_tol = cfg->sp2_trace_tol;
    const int max_iter = cfg->sp2_maxit;
    const int64_t n = F_orth->n;
    if (nocc <= 0 || nocc >= n) {
        const gdft_mark mk = gdft_arena_mark();
        gdft_bcsr M;
        if (gdft_bcsr_eye(n, F_orth->blk_sz, (nocc >= n) ? 1.0 : 0.0, &M) != 0
            || gdft_bcsr_save(&M, slot_p, P_out) != 0) {
            gdft_arena_free(mk);
            return -2;
        }
        gdft_arena_free(mk);
        return 0;
    }

    double emin = 0.0, emax = 1.0;
    if (emin_io && emax_io && (*emax_io > *emin_io)) {
        emin = *emin_io;
        emax = *emax_io;
    } else {
        gdft_bcsr_spec_bounds(bl, F_orth, cfg->lanczos_k, cfg->lanczos_tol, cfg->lanczos_pad, &emin, &emax);
        if (emin_io) *emin_io = emin;
        if (emax_io) *emax_io = emax;
    }
    const double span = (emax - emin) > cfg->lanczos_tol ? (emax - emin) : 1.0;

    if (F_orth->data != P_out->data) {
        if (gdft_bcsr_save(F_orth, slot_p, P_out) != 0)
            return -2;
    }
    if (bcsr_has_diag(P_out)) {
        bcsr_scale_diag(P_out, -1.0 / span, emax / span);
    } else if (bcsr_axpy_diag_slot(-1.0 / span, F_orth, 0.0, F_orth, emax / span, tau, slot_p, cfg->slot_u, P_out) != 0) {
        return -2;
    }

    double bL = 0.0, bH = 1.0;
    int can_acc = 0;
    if (have_hl && e_homo < e_lumo) {
        bL = (emax - e_lumo) / span;
        bH = (emax - e_homo) / span;
        if (bL < 0.0) bL = 0.0;
        if (bL > 1.0) bL = 1.0;
        if (bH < 0.0) bH = 0.0;
        if (bH > 1.0) bH = 1.0;
        if (bL < bH && (bL > 1e-2 || bH < 1.0 - 1e-2))
            can_acc = 1;
    }

    const double target = (double)nocc;
    double prev1_tr = -1e30, prev2_tr = -1e30, prev_td = 1e30;
    int prev_br = -1;
    const double q_lim = sqrt(0.1 * use_tol);
    int cur_p = slot_p, cur_x2 = slot_x2;

    for (int it = 0; it < max_iter; it++) {
        const double tr_x = gdft_bcsr_trace(P_out);
        int do_acc = 0;
        const int acc_sq = (tr_x > target);
        double a = 0.0, sc = 1.0;
        if (can_acc && bcsr_has_diag(P_out)) {
            if (acc_sq && bL > 1e-3) {
                a = 0.5 * bL;
                sc = 1.0 / (1.0 - a);
                do_acc = 1;
            } else if (!acc_sq && (1.0 - bH) > 1e-3) {
                a = 0.5 * (1.0 - bH);
                sc = 1.0 / (1.0 - a);
                do_acc = 1;
            }
        }
        if (do_acc) {
            if (acc_sq) {
                bcsr_scale_diag(P_out, sc, -a * sc);
                gdft_bcsr X2;
                if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &X2, 0) != 0)
                    return -2;
                *P_out = X2;
                const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
                bL = (bL - a) * sc; bL *= bL;
                bH = (bH - a) * sc; bH *= bH;
            } else {
                bcsr_scale_diag(P_out, -sc, (1.0 - a) * sc);
                gdft_bcsr Y2;
                if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &Y2, 0) != 0)
                    return -2;
                if (bcsr_has_diag(&Y2)) {
                    bcsr_scale_diag(&Y2, -1.0, 1.0);
                    *P_out = Y2;
                    const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
                } else if (bcsr_axpy_diag_slot(-1.0, &Y2, 0.0, &Y2, 1.0, tau, cur_p, cfg->slot_u, P_out) != 0) {
                    return -2;
                }
                const double uH = ((1.0 - bH) - a) * sc;
                const double uL = ((1.0 - bL) - a) * sc;
                bH = 1.0 - uH * uH;
                bL = 1.0 - uL * uL;
            }
            if (bL < 1e-3) bL = 0.0;
            if (1.0 - bH < 1e-3) bH = 1.0;
            if (bL == 0.0 && bH == 1.0) can_acc = 0;
            prev_br = -1;
            prev1_tr = -1e30;
            prev2_tr = -1e30;
            continue;
        }

        gdft_bcsr X2;
        if (gdft_bcsr_syrk_slot(bl, P_out, 1.0, tau, cur_x2, cfg->slot_u, cfg->slot_panel, &X2, 0) != 0)
            return -2;
        const double tr_x2 = gdft_bcsr_trace(&X2);
        const double tr_diff = fabs(tr_x - tr_x2);
        if (tr_diff < use_tol * (double)n && fabs(tr_x - target) < tr_tol * (double)n) {
            if (tr_diff < use_tol || bcsr_max_diff(P_out, &X2) < use_tol) {
                if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
                    return -2;
                return 0;
            }
        }
        if (it >= cfg->sp2_degen_iter
            && (fabs(tr_x - prev2_tr) < cfg->sp2_degen_tol || it == max_iter - 1)
            && fabs(tr_x2 - tr_x) > cfg->sp2_trace_tol) {
            const double alpha = (target - tr_x) / (tr_x2 - tr_x);
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr Xproj;
            if (gdft_bcsr_axpy(1.0 - alpha, P_out, alpha, &X2, tau, &Xproj) != 0
                || gdft_bcsr_save(&Xproj, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
            return 0;
        }
        prev2_tr = prev1_tr;
        prev1_tr = tr_x;
        const int take_sq = (fabs(tr_x2 - target) < fabs(2.0 * tr_x - tr_x2 - target));
        const double tr_nxt = take_sq ? tr_x2 : (2.0 * tr_x - tr_x2);
        if (take_sq) {
            *P_out = X2;
            const int tmp_s = cur_p; cur_p = cur_x2; cur_x2 = tmp_s;
        } else {
            if (bcsr_axpy_diag_slot(2.0, P_out, -1.0, &X2, 0.0, tau, cur_p, cfg->slot_u, P_out) != 0)
                return -2;
        }
        if (prev_br != -1 && prev_br != take_sq && prev_td < q_lim && tr_diff < q_lim
            && fabs(tr_nxt - target) < tr_tol * (double)n) {
            if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
                return -2;
            return 0;
        }
        prev_br = take_sq;
        prev_td = tr_diff;
    }
    if (cur_p != slot_p && gdft_bcsr_save(P_out, slot_p, P_out) != 0)
        return -2;
    return 0;
}

int gdft_bcsr_sp2_bounds_slot(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out,
    double *emin_io, double *emax_io) {
    return gdft_bcsr_sp2_acc_slot(bl, nocc, F_orth, tol, cfg, slot_p, slot_x2, P_out, emin_io, emax_io, 0.0, 0.0, 0);
}

int gdft_bcsr_sp2_slot(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double tol,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, int slot_x2, gdft_bcsr *P_out) {
    return gdft_bcsr_sp2_acc_slot(bl, nocc, F_orth, tol, cfg, slot_p, slot_x2, P_out, NULL, NULL, 0.0, 0.0, 0);
}

int gdft_bcsr_fermi_slot(const gdft_blas *bl, int64_t nocc, const gdft_bcsr *F_orth, double beta_ha,
    const gdft_bcsr_solv_cfg *cfg, int slot_p, gdft_bcsr *P_out, int nthreads) {
    GDFT_SPAN_STAGE(sp_fd, "bcsr", "fermi_slot");
    if (!bl || !F_orth || !P_out || F_orth->n <= 0 || beta_ha <= 0.0)
        return -1;
    gdft_bcsr_solv_cfg dc;
    if (!cfg) {
        gdft_bcsr_solv_cfg_init(&dc);
        cfg = &dc;
    }
    const double tau = cfg->tau_blk;
    const int64_t n = F_orth->n;
    double emin = 0.0, emax = 1.0;
    gdft_bcsr_spec_bounds(bl, F_orth, cfg->lanczos_k, cfg->lanczos_tol, cfg->lanczos_pad, &emin, &emax);
    const double hw = 0.5 * ((emax - emin) > cfg->lanczos_tol ? (emax - emin) : 1.0);
    int m = 2;
    double scale = beta_ha * 0.25;
    while (scale * hw > cfg->fermi_hw_cut && m < cfg->fermi_max_depth) {
        scale *= 0.5;
        m++;
    }
    double lo = emin - 1.0, hi = emax + 1.0;
    const double target = (double)nocc;
    for (int bis = 0; bis < cfg->fermi_maxit; bis++) {
        const double mu = 0.5 * (lo + hi);
        {
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr I_mat, X0;
            if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
                || gdft_bcsr_axpy(0.5 + scale * mu, &I_mat, -scale, F_orth, tau, &X0) != 0
                || gdft_bcsr_save(&X0, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        for (int k = 0; k < m; k++) {
            const gdft_mark mk = gdft_arena_mark();
            gdft_bcsr I_mat, X2, A, Y, AY, T, Yn, Xn;
            if (gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &I_mat) != 0
                || gdft_bcsr_gemm(bl, P_out, P_out, 1.0, tau, &X2, nthreads) != 0
                || gdft_bcsr_axpy(1.0, &I_mat, -2.0, P_out, tau, &T) != 0
                || gdft_bcsr_axpy(1.0, &T, 2.0, &X2, tau, &A) != 0
                || gdft_bcsr_eye(n, F_orth->blk_sz, 1.0, &Y) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            for (int ns = 0; ns < cfg->fermi_ns_iter; ns++) {
                if (gdft_bcsr_gemm(bl, &A, &Y, 1.0, tau, &AY, nthreads) != 0
                    || gdft_bcsr_axpy(2.0, &I_mat, -1.0, &AY, tau, &T) != 0
                    || gdft_bcsr_gemm(bl, &Y, &T, 1.0, tau, &Yn, nthreads) != 0) {
                    gdft_arena_free(mk);
                    return -2;
                }
                Y = Yn;
            }
            if (gdft_bcsr_gemm(bl, &X2, &Y, 1.0, tau, &Xn, nthreads) != 0
                || gdft_bcsr_save(&Xn, slot_p, P_out) != 0) {
                gdft_arena_free(mk);
                return -2;
            }
            gdft_arena_free(mk);
        }
        const double tr = gdft_bcsr_trace(P_out);
        if (fabs(tr - target) < cfg->fermi_tol)
            break;
        if (tr < target)
            lo = mu;
        else
            hi = mu;
    }
    return 0;
}
