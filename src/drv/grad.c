/* Analytic nuclear gradient of a converged restricted or unrestricted wave function. */
#include "gdft_arena.h"
#include "gdft_hint.h"
#include "gdft_trc.h"
#include "priv.h"
#include <stdlib.h>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

typedef int (*grad_cint_fn)(double *, const int *, const int *, const int *, int, const int *, int, const double *,
    void *, double *);

typedef struct {
    int64_t nk;
    int64_t k;
} grad_ax_ord;

static int grad_ax_cmp(const void *a, const void *b) {
    const grad_ax_ord *xa = (const grad_ax_ord *)a, *xb = (const grad_ax_ord *)b;
    return (xb->nk > xa->nk) - (xb->nk < xa->nk);
}

static inline int grad_tid(void) {
#ifdef _OPENMP
    return omp_get_thread_num();
#else
    return 0;
#endif
}

static inline void grad_dot3_simd(const double *restrict blk, const double *restrict loc, int64_t size,
    double *restrict orb, double *restrict aux_acc) {
    const double *restrict v0 = blk;
    const double *restrict v1 = blk + size;
    const double *restrict v2 = blk + 2 * size;
    double t0 = 0.0, t1 = 0.0, t2 = 0.0;
    int64_t t = 0;
#if defined(__aarch64__) && defined(__ARM_NEON)
    float64x2_t a0 = vdupq_n_f64(0.0), a1 = vdupq_n_f64(0.0), a2 = vdupq_n_f64(0.0);
    for (; t + 2 <= size; t += 2) {
        const float64x2_t lv = vld1q_f64(loc + t);
        a0 = vfmaq_f64(a0, vld1q_f64(v0 + t), lv);
        a1 = vfmaq_f64(a1, vld1q_f64(v1 + t), lv);
        a2 = vfmaq_f64(a2, vld1q_f64(v2 + t), lv);
    }
    t0 = vaddvq_f64(a0);
    t1 = vaddvq_f64(a1);
    t2 = vaddvq_f64(a2);
#elif defined(__AVX2__) && defined(__FMA__)
    __m256d a0 = _mm256_setzero_pd(), a1 = _mm256_setzero_pd(), a2 = _mm256_setzero_pd();
    for (; t + 4 <= size; t += 4) {
        const __m256d lv = _mm256_loadu_pd(loc + t);
        a0 = _mm256_fmadd_pd(_mm256_loadu_pd(v0 + t), lv, a0);
        a1 = _mm256_fmadd_pd(_mm256_loadu_pd(v1 + t), lv, a1);
        a2 = _mm256_fmadd_pd(_mm256_loadu_pd(v2 + t), lv, a2);
    }
    double b0[4], b1[4], b2[4];
    _mm256_storeu_pd(b0, a0);
    _mm256_storeu_pd(b1, a1);
    _mm256_storeu_pd(b2, a2);
    t0 = (b0[0] + b0[1]) + (b0[2] + b0[3]);
    t1 = (b1[0] + b1[1]) + (b1[2] + b1[3]);
    t2 = (b2[0] + b2[1]) + (b2[2] + b2[3]);
#else
#pragma omp simd reduction(+ : t0, t1, t2)
    for (int64_t i = 0; i < size; i++) {
        const double lv = loc[i];
        t0 += v0[i] * lv;
        t1 += v1[i] * lv;
        t2 += v2[i] * lv;
    }
    t = size;
#endif
    for (; t < size; t++) {
        const double lv = loc[t];
        t0 += v0[t] * lv;
        t1 += v1[t] * lv;
        t2 += v2[t] * lv;
    }
    orb[0] += t0;
    orb[1] += t1;
    orb[2] += t2;
    aux_acc[0] -= 2.0 * t0;
    aux_acc[1] -= 2.0 * t1;
    aux_acc[2] -= 2.0 * t2;
}

static const double _GRAD_DF_EX_CUT = 1.0e-14;
static const int64_t _GRAD_DF_QBLK = 64;

static int grad_df_coul_coeff(const gdft_blas *bl, const gdft_dfit *d, int64_t n, const double *dens, int has_coul,
    int nth, double *coeff) {
    const gdft_metfac *mf = &d->mf;
    const int64_t naux = mf->naux, nfit = mf->nfit;
    if (!has_coul) {
        memset(coeff, 0, (size_t)naux * sizeof(double));
        return 0;
    }
    if (d->pack) {
        gdft_df_coul_store(bl, d->store, mf, n, d->pack, dens, 1, coeff, NULL, nth);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    double *g = gdft_take((size_t)(nfit > 0 ? nfit : 1) * sizeof(double));
    if (!g || gdft_df_proj_mat(bl, d->store, nfit, n, dens, g, nth) != 0) {
        gdft_arena_free(mk);
        return -1;
    }
    if (mf->low) {
        memcpy(coeff, g, (size_t)naux * sizeof(double));
        gdft_metfac_coeff(bl, mf, coeff, 1);
    } else {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, 1, nfit, 1.0, mf->rm12, nfit, g, 1, 0.0, coeff, 1);
    }
    gdft_arena_free(mk);
    return 0;
}

static int grad_df_ex_one_q(const gdft_blas *bl, const gdft_df_pk *pk, const double *facs, int64_t q, int64_t n,
    const double *occ, int64_t no, int32_t *map, int32_t *act, int32_t *nz_k, double *x_q) {
    const int64_t oo = no * no;
    int64_t na = 0, nnz = 0;
    if (pk) {
        const int64_t nsig = pk->nsig;
        const int32_t *restrict pi = pk->pair_i, *restrict pj = pk->pair_j;
        const double *restrict src = pk->data + q * nsig;
        for (int64_t k = 0; k < nsig; k++) {
            if (fabs(src[k]) <= _GRAD_DF_EX_CUT)
                continue;
            const int32_t i = pi[k], j = pj[k];
            if (map[i] < 0) {
                map[i] = (int32_t)na;
                act[na++] = i;
            }
            if (map[j] < 0) {
                map[j] = (int32_t)na;
                act[na++] = j;
            }
            nz_k[nnz++] = (int32_t)k;
        }
        if (na == 0) {
            memset(x_q, 0, (size_t)oo * sizeof(double));
            return 0;
        }
        const gdft_mark qm = gdft_arena_mark();
        double *b_act = gdft_take_zeros((size_t)(na * na) * sizeof(double));
        double *c_act = gdft_take((size_t)(na * no) * sizeof(double));
        double *half_act = gdft_take((size_t)(na * no) * sizeof(double));
        if (!b_act || !c_act || !half_act) {
            for (int64_t a = 0; a < na; a++)
                map[act[a]] = -1;
            gdft_arena_free(qm);
            return -1;
        }
        for (int64_t m = 0; m < nnz; m++) {
            const int64_t k = nz_k[m];
            const int64_t ai = map[pi[k]], aj = map[pj[k]];
            const double v = src[k];
            b_act[ai * na + aj] = v;
            b_act[aj * na + ai] = v;
        }
        for (int64_t a = 0; a < na; a++) {
            const int64_t mu = act[a];
            map[mu] = -1;
            memcpy(c_act + a * no, occ + mu * no, (size_t)no * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, no, na, 1.0, b_act, na, c_act, no, 0.0, half_act, no);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, no, na, 1.0, c_act, no, half_act, no, 0.0, x_q, no);
        gdft_arena_free(qm);
        return 0;
    }
    const double *bq = facs + q * n * n;
    for (int64_t i = 0; i < n; i++) {
        const double *restrict row = bq + i * n;
        double pk_v = 0.0;
        GDFT_SIMD_GCC(omp simd reduction(max : pk_v))
        for (int64_t j = 0; j < n; j++) {
            const double av = fabs(row[j]);
            pk_v = av > pk_v ? av : pk_v;
        }
        if (pk_v > _GRAD_DF_EX_CUT)
            act[na++] = (int32_t)i;
    }
    if (na == 0) {
        memset(x_q, 0, (size_t)oo * sizeof(double));
        return 0;
    }
    const gdft_mark qm = gdft_arena_mark();
    double *b_act = gdft_take((size_t)(na * na) * sizeof(double));
    double *c_act = gdft_take((size_t)(na * no) * sizeof(double));
    double *half_act = gdft_take((size_t)(na * no) * sizeof(double));
    if (!b_act || !c_act || !half_act) {
        gdft_arena_free(qm);
        return -1;
    }
    for (int64_t a = 0; a < na; a++) {
        const int64_t mu = act[a];
        const double *restrict row = bq + mu * n;
        double *restrict dst = b_act + a * na;
        for (int64_t b = 0; b < na; b++)
            dst[b] = row[act[b]];
        memcpy(c_act + a * no, occ + mu * no, (size_t)no * sizeof(double));
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, na, no, na, 1.0, b_act, na, c_act, no, 0.0, half_act, no);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, no, no, na, 1.0, c_act, no, half_act, no, 0.0, x_q, no);
    gdft_arena_free(qm);
    return 0;
}

static int grad_df_ex_panel(const gdft_blas *bl, const gdft_df_pk *pk, const double *facs, int64_t q0, int64_t nq,
    int64_t n, const double *occ, int64_t no, int nth, double *x_out) {
    const int64_t oo = no * no;
    const int64_t nsig = pk ? pk->nsig : 0;
    const gdft_mark mk = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(int));
    if (!fail_pad) {
        gdft_arena_free(mk);
        return -1;
    }
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
        const gdft_mark tm = gdft_arena_mark();
        const int tid = grad_tid();
        int32_t *map = pk ? gdft_take((size_t)n * sizeof(int32_t)) : NULL;
        int32_t *act = gdft_take((size_t)n * sizeof(int32_t));
        int32_t *nz_k = pk ? gdft_take((size_t)(nsig > 0 ? nsig : 1) * sizeof(int32_t)) : NULL;
        int bad = !act || (pk && (!map || !nz_k));
        if (map) {
            for (int64_t i = 0; i < n; i++)
                map[i] = -1;
        }
        if (bad)
            fail_pad[tid * 16] = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t dq = 0; dq < nq; dq++) {
            if (bad)
                continue;
            if (grad_df_ex_one_q(bl, pk, facs, q0 + dq, n, occ, no, map, act, nz_k, x_out + dq * oo) != 0) {
                bad = 1;
                fail_pad[tid * 16] = 1;
            }
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    int failed = 0;
    for (int t = 0; t < nth; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(mk);
    return failed ? -1 : 0;
}

static int grad_df_ex_gamma(const gdft_blas *bl, const gdft_dfit *d, int64_t n, const double *occ, int64_t no,
    int nth, double *gamma_out) {
    GDFT_SPAN_FN("drv");
    const gdft_metfac *mf = &d->mf;
    const int64_t naux = mf->naux, nfit = mf->nfit, oo = no * no;
    const int is_pk = gdft_df_store_is_pk(d->store);
    const gdft_df_pk *pk = is_pk ? gdft_df_store_pk_ptr(d->store) : NULL;
    const double *facs = is_pk ? NULL : gdft_df_store_dense(d->store);
    if ((is_pk && (!pk || !pk->data)) || (!is_pk && !facs))
        return -1;
    if (nfit == 0) {
        memset(gamma_out, 0, (size_t)(naux * oo) * sizeof(double));
        return 0;
    }
    if (mf->low) {
        if (grad_df_ex_panel(bl, pk, facs, 0, nfit, n, occ, no, nth, gamma_out) != 0)
            return -1;
        gdft_metfac_rx(bl, mf, oo, gamma_out, nth);
        return 0;
    }
    const gdft_mark mk = gdft_arena_mark();
    const int64_t qblk = nfit < _GRAD_DF_QBLK ? nfit : _GRAD_DF_QBLK;
    double *x_blk = gdft_take((size_t)(qblk * oo) * sizeof(double));
    if (!x_blk) {
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t q0 = 0; q0 < nfit; q0 += qblk) {
        const int64_t nq = nfit - q0 < qblk ? nfit - q0 : qblk;
        if (grad_df_ex_panel(bl, pk, facs, q0, nq, n, occ, no, nth, x_blk) != 0) {
            gdft_arena_free(mk);
            return -1;
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux, oo, nq, 1.0, mf->rm12 + q0, nfit, x_blk, oo,
            q0 == 0 ? 0.0 : 1.0, gamma_out, oo);
    }
    gdft_arena_free(mk);
    return 0;
}

static void grad_df_scan_wmax(const double *restrict w_sk, const int64_t *restrict offs, int64_t norb, int64_t n,
    int64_t nk, double *restrict wmax) {
    const int64_t nn = n * n, npairs = norb * (norb + 1) / 2;
    memset(wmax, 0, (size_t)npairs * sizeof(double));
    for (int64_t c = 0; c < nk; c++) {
        const double *restrict wc = w_sk + c * nn;
        for (int64_t i = 0; i < norb; i++) {
            const int64_t i0 = offs[i], i1 = offs[i + 1];
            double *restrict wrow = wmax + i * (i + 1) / 2;
            for (int64_t a = i0; a < i1; a++) {
                const double *restrict row = wc + a * n;
                for (int64_t j = 0; j <= i; j++) {
                    const int64_t j0 = offs[j], j1 = offs[j + 1];
                    double pk = wrow[j];
                    GDFT_SIMD_GCC(omp simd reduction(max : pk))
                    for (int64_t b = j0; b < j1; b++) {
                        const double av = fabs(row[b]);
                        pk = av > pk ? av : pk;
                    }
                    wrow[j] = pk;
                }
            }
        }
    }
}

static int grad_df_3c_stream(const gdft_blas *bl, const gdft_dfit *d, const gdft_job *job, const gdft_mol *m,
    const double *schwarz, const double *dens, int has_coul, const double *coeff, const double *const *occ,
    const double *const *gamma, const int64_t *no, int nset, double hyb_x, double gtol, int nth, double *orb_rows,
    double *aux_rows) {
    GDFT_SPAN_FN("drv");
    const gdft_cint *ci = job->ci;
    const int64_t norb = m->nbas, naxsh = d->nsh - norb, n = d->offs[norb], nn = n * n;
    const int64_t npairs = norb * (norb + 1) / 2;
    int64_t max_sh = 1, max_ax = 1, most_o = 0;
    for (int64_t s = 0; s < d->nsh; s++) {
        const int64_t w = d->offs[s + 1] - d->offs[s];
        if (w > max_sh)
            max_sh = w;
        if (s >= norb && w > max_ax)
            max_ax = w;
    }
    for (int s = 0; hyb_x != 0.0 && s < nset; s++)
        if (no[s] > most_o)
            most_o = no[s];
    double max_schw = 0.0;
    for (int64_t i = 0; i < norb; i++)
        for (int64_t j = 0; j <= i; j++)
            if (schwarz[i * norb + j] > max_schw)
                max_schw = schwarz[i * norb + j];

    void *opt = NULL;
    ci->opt_iperi3c(&opt, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const int64_t w3 = gdft_query_work(ci->iperi3c, 3, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const grad_cint_fn fn3 = (grad_cint_fn)(uintptr_t)ci->iperi3c;

    const gdft_mark mk = gdft_arena_mark();
    grad_ax_ord *ord = gdft_take((size_t)(naxsh > 0 ? naxsh : 1) * sizeof(grad_ax_ord));
    const int64_t wid = 3 * norb, wid_pad = ((wid + 7) & ~(int64_t)7);
    double *parts = gdft_take_zeros((size_t)nth * (size_t)wid_pad * sizeof(double));
    int *fail_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(int));
    if (!ord || !parts || !fail_pad) {
        ci->opt_del(&opt);
        gdft_arena_free(mk);
        return -1;
    }
    for (int64_t k = 0; k < naxsh; k++)
        ord[k] = (grad_ax_ord) { d->offs[norb + k + 1] - d->offs[norb + k], k };
    qsort(ord, (size_t)naxsh, sizeof(grad_ax_ord), grad_ax_cmp);

    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
        const gdft_mark tm = gdft_arena_mark();
        const int tid = grad_tid();
        double *mine = parts + (size_t)tid * (size_t)wid_pad;
        double *w_sk = gdft_take((size_t)(max_ax * nn) * sizeof(double));
        double *half = most_o ? gdft_take((size_t)(n * most_o) * sizeof(double)) : NULL;
        double *blk = gdft_take((size_t)(3 * max_sh * max_sh * max_sh) * sizeof(double));
        double *loc_ji = gdft_take((size_t)(max_sh * max_sh * max_sh) * sizeof(double));
        double *loc_ij = gdft_take((size_t)(max_sh * max_sh * max_sh) * sizeof(double));
        double *work = gdft_take((size_t)(w3 > 0 ? w3 : 1) * sizeof(double));
        double *wmax = gdft_take((size_t)(npairs > 0 ? npairs : 1) * sizeof(double));
        const int bad = !w_sk || (most_o && !half) || !blk || !loc_ji || !loc_ij || !work || !wmax;
        if (bad)
            fail_pad[tid * 16] = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t ak = 0; ak < naxsh; ak++) {
            if (bad)
                continue;
            const int64_t k = ord[ak].k, sk = norb + k;
            const int64_t k0 = d->offs[sk] - n, nk = d->offs[sk + 1] - d->offs[sk];
            for (int64_t c = 0; c < nk; c++) {
                double *restrict wc = w_sk + c * nn;
                if (has_coul) {
                    const double cp = coeff[k0 + c];
#pragma omp simd
                    for (int64_t e = 0; e < nn; e++)
                        wc[e] = cp * dens[e];
                } else {
                    memset(wc, 0, (size_t)nn * sizeof(double));
                }
                for (int s = 0; hyb_x != 0.0 && s < nset; s++) {
                    const int64_t o = no[s];
                    if (!o)
                        continue;
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, o, 1.0, occ[s], o, gamma[s] + (k0 + c) * o * o, o,
                        0.0, half, o);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, o, -0.5 * hyb_x, half, o, occ[s], o, 1.0, wc, n);
                }
            }
            grad_df_scan_wmax(w_sk, d->offs, norb, n, nk, wmax);
            double k_peak = 0.0;
            for (int64_t p = 0; p < npairs; p++)
                if (wmax[p] > k_peak)
                    k_peak = wmax[p];
            double aux_acc[3] = { 0.0, 0.0, 0.0 };
            if (k_peak * max_schw < gtol) {
                for (int ax = 0; ax < 3; ax++)
                    aux_rows[3 * k + ax] = 0.0;
                continue;
            }
            for (int64_t i = 0; i < norb; i++) {
                const int64_t i0 = d->offs[i], ni = d->offs[i + 1] - i0;
                const double *restrict wrow = wmax + i * (i + 1) / 2;
                const double *restrict srow = schwarz + i * norb;
                for (int64_t j = 0; j <= i; j++) {
                    if (srow[j] * wrow[j] < gtol)
                        continue;
                    const int64_t j0 = d->offs[j], nj = d->offs[j + 1] - j0;
                    const int64_t nij = ni * nj, size = nij * nk;
                    if (i == j) {
                        int shs[3] = { (int)i, (int)i, (int)sk };
                        if (fn3(blk, NULL, shs, m->atm, m->natm, d->bas, d->nsh, d->env, opt, work)) {
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict wc = w_sk + c * nn;
                                double *restrict dst_c = loc_ji + c * nij;
                                for (int64_t a = 0; a < ni; a++)
                                    memcpy(dst_c + a * ni, wc + (i0 + a) * n + i0, (size_t)ni * sizeof(double));
                            }
                            grad_dot3_simd(blk, loc_ji, size, mine + 3 * i, aux_acc);
                        }
                    } else {
                        int gathered = 0;
                        int shs_ji[3] = { (int)j, (int)i, (int)sk };
                        if (fn3(blk, NULL, shs_ji, m->atm, m->natm, d->bas, d->nsh, d->env, opt, work)) {
                            for (int64_t c = 0; c < nk; c++) {
                                const double *restrict wc = w_sk + c * nn;
                                double *restrict dst_c = loc_ji + c * nij;
                                for (int64_t a = 0; a < ni; a++)
                                    memcpy(dst_c + a * nj, wc + (i0 + a) * n + j0, (size_t)nj * sizeof(double));
                            }
                            gathered = 1;
                            grad_dot3_simd(blk, loc_ji, size, mine + 3 * j, aux_acc);
                        }
                        int shs_ij[3] = { (int)i, (int)j, (int)sk };
                        if (fn3(blk, NULL, shs_ij, m->atm, m->natm, d->bas, d->nsh, d->env, opt, work)) {
                            const double *use_ij = loc_ij;
                            if (gathered) {
                                if (ni == 1 || nj == 1) {
                                    use_ij = loc_ji;
                                } else {
                                    for (int64_t c = 0; c < nk; c++) {
                                        const double *restrict sc = loc_ji + c * nij;
                                        double *restrict dc = loc_ij + c * nij;
                                        for (int64_t a = 0; a < ni; a++)
                                            for (int64_t b = 0; b < nj; b++)
                                                dc[b * ni + a] = sc[a * nj + b];
                                    }
                                }
                            } else {
                                for (int64_t c = 0; c < nk; c++) {
                                    const double *restrict wc = w_sk + c * nn;
                                    double *restrict dc = loc_ij + c * nij;
                                    for (int64_t b = 0; b < nj; b++)
                                        for (int64_t a = 0; a < ni; a++)
                                            dc[b * ni + a] = wc[(i0 + a) * n + j0 + b];
                                }
                            }
                            grad_dot3_simd(blk, use_ij, size, mine + 3 * i, aux_acc);
                        }
                    }
                }
            }
            for (int ax = 0; ax < 3; ax++)
                aux_rows[3 * k + ax] = aux_acc[ax];
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    ci->opt_del(&opt);
    int failed = 0;
    for (int t = 0; t < nth; t++)
        failed |= fail_pad[t * 16];
    if (!failed) {
        for (int64_t t = 0; t < wid; t++) {
            double tot = 0.0;
            for (int thr = 0; thr < nth; thr++)
                tot += parts[(size_t)thr * (size_t)wid_pad + t];
            orb_rows[t] = tot;
        }
    }
    gdft_arena_free(mk);
    return failed ? -1 : 0;
}

static int grad_df_2c_stream(const gdft_blas *bl, const gdft_dfit *d, const gdft_job *job, const gdft_mol *m,
    int has_coul, const double *coeff, const double *const *gamma, const int64_t *no, int nset, double hyb_x, int nth,
    double *rows) {
    GDFT_SPAN_FN("drv");
    const gdft_cint *ci = job->ci;
    const int64_t norb = m->nbas, naxsh = d->nsh - norb, n = d->offs[norb], naux = d->offs[d->nsh] - n;
    memset(rows, 0, (size_t)(3 * naux) * sizeof(double));
    const int has_ex = (hyb_x != 0.0);
    if (!has_coul && !has_ex)
        return 0;
    int64_t max_ax = 1;
    for (int64_t s = norb; s < d->nsh; s++) {
        const int64_t w = d->offs[s + 1] - d->offs[s];
        if (w > max_ax)
            max_ax = w;
    }
    const int64_t w2 = gdft_query_work(ci->iperi2c, 2, (int *)m->atm, m->natm, d->bas, d->nsh, d->env);
    const grad_cint_fn fn2 = (grad_cint_fn)(uintptr_t)ci->iperi2c;
    const gdft_mark mk = gdft_arena_mark();
    int *fail_pad = gdft_take_zeros((size_t)(nth * 16) * sizeof(int));
    if (!fail_pad) {
        gdft_arena_free(mk);
        return -1;
    }
    const int saved = bl->get_threads ? bl->get_threads() : 0;
    if (bl->set_threads)
        bl->set_threads(1);
#pragma omp parallel num_threads(nth)
    {
        GDFT_SPAN_WORK("drv");
        const gdft_mark tm = gdft_arena_mark();
        double *blk = gdft_take((size_t)(3 * max_ax * max_ax) * sizeof(double));
        double *work = gdft_take((size_t)(w2 > 0 ? w2 : 1) * sizeof(double));
        double *m_strip = has_ex ? gdft_take((size_t)(max_ax * naux) * sizeof(double)) : NULL;
        const int bad = !blk || !work || (has_ex && !m_strip);
        if (bad)
            fail_pad[grad_tid() * 16] = 1;
#pragma omp for schedule(dynamic, 1)
        for (int64_t si = 0; si < naxsh; si++) {
            if (bad)
                continue;
            const int64_t p0 = d->offs[norb + si] - n, ni = d->offs[norb + si + 1] - d->offs[norb + si];
            if (has_ex) {
                for (int64_t a = 0; a < ni; a++) {
                    double *restrict mrow = m_strip + a * naux;
                    if (has_coul) {
                        const double cp = coeff[p0 + a];
#pragma omp simd
                        for (int64_t q = 0; q < naux; q++)
                            mrow[q] = cp * coeff[q];
                    } else {
                        memset(mrow, 0, (size_t)naux * sizeof(double));
                    }
                }
                for (int s = 0; s < nset; s++) {
                    if (!no[s] || !gamma[s])
                        continue;
                    const int64_t oo = no[s] * no[s];
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ni, naux, oo, -0.5 * hyb_x, gamma[s] + p0 * oo, oo,
                        gamma[s], oo, 1.0, m_strip, naux);
                }
            }
            for (int64_t sj = 0; sj < naxsh; sj++) {
                const int64_t q0 = d->offs[norb + sj] - n, nj = d->offs[norb + sj + 1] - d->offs[norb + sj];
                int shs[2] = { (int)(norb + si), (int)(norb + sj) };
                if (!fn2(blk, NULL, shs, m->atm, m->natm, d->bas, d->nsh, d->env, NULL, work))
                    continue;
                const int64_t nij = ni * nj;
                if (has_ex) {
                    for (int ax = 0; ax < 3; ax++) {
                        const double *restrict ba = blk + ax * nij;
                        for (int64_t a = 0; a < ni; a++) {
                            const double *restrict mrow = m_strip + a * naux + q0;
                            double acc = 0.0;
                            for (int64_t b = 0; b < nj; b++)
                                acc += ba[b * ni + a] * mrow[b];
                            rows[3 * (p0 + a) + ax] += acc;
                        }
                    }
                } else {
                    for (int ax = 0; ax < 3; ax++) {
                        const double *restrict ba = blk + ax * nij;
                        for (int64_t a = 0; a < ni; a++) {
                            const double cp = coeff[p0 + a];
                            double acc = 0.0;
                            for (int64_t b = 0; b < nj; b++)
                                acc += ba[b * ni + a] * coeff[q0 + b];
                            rows[3 * (p0 + a) + ax] += cp * acc;
                        }
                    }
                }
            }
        }
        gdft_arena_free(tm);
    }
    if (bl->set_threads && saved > 0)
        bl->set_threads(saved);
    int failed = 0;
    for (int t = 0; t < nth; t++)
        failed |= fail_pad[t * 16];
    gdft_arena_free(mk);
    return failed ? -1 : 0;
}

static int grad_df_stream(const gdft_dfit *d, const gdft_job *job, const gdft_mol *m, const double *schwarz,
    const double *dens, int has_coul, const double *const *occ, const int64_t *no, int nset, double hyb_in,
    double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const double hyb_x = (double)nset * hyb_in;
    const double gtol = job->dfit_grad_tol > 0.0 ? job->dfit_grad_tol : 1e-11;
    if (d->pack && hyb_x != 0.0)
        return -1;
    if (gdft_df_store_is_lazy_pk(d->store) && gdft_df_store_ensure(d->store) != 0)
        return -1;
    const int64_t norb = m->nbas, n = d->offs[norb], naux = d->offs[d->nsh] - n, nax = d->nsh - norb;
    const gdft_mark mk = gdft_arena_mark();
    double *coeff = gdft_take((size_t)naux * sizeof(double));
    double *orb = gdft_take_zeros((size_t)(3 * norb) * sizeof(double));
    double *aux = gdft_take_zeros((size_t)(3 * nax) * sizeof(double));
    double *rows = gdft_take((size_t)(3 * naux) * sizeof(double));
    double *gamma[2] = { NULL, NULL };
    int bad = !coeff || !orb || !aux || !rows;
    if (!bad)
        bad = grad_df_coul_coeff(bl, d, n, dens, has_coul, nth, coeff);
    for (int s = 0; !bad && hyb_x != 0.0 && s < nset; s++) {
        if (!no[s])
            continue;
        gamma[s] = gdft_take((size_t)(naux * no[s] * no[s]) * sizeof(double));
        if (!gamma[s] || grad_df_ex_gamma(bl, d, n, occ[s], no[s], nth, gamma[s]) != 0)
            bad = 1;
    }
    const double *g_ptrs[2] = { gamma[0], gamma[1] };
    if (!bad) {
        bad = grad_df_3c_stream(bl, d, job, m, schwarz, dens, has_coul, coeff, occ, g_ptrs, no, nset, hyb_x, gtol, nth,
            orb, aux);
    }
    if (!bad)
        bad = grad_df_2c_stream(bl, d, job, m, has_coul, coeff, g_ptrs, no, nset, hyb_x, nth, rows);
    if (!bad) {
        for (int64_t s = 0; s < d->nsh; s++) {
            const int64_t a = d->bas[s * BAS_SLOTS + ATOM_OF];
            for (int k = 0; k < 3; k++) {
                if (s < norb) {
                    grad[3 * a + k] -= 2.0 * orb[3 * s + k];
                    continue;
                }
                grad[3 * a + k] -= aux[3 * (s - norb) + k];
                for (int64_t p = d->offs[s] - n; p < d->offs[s + 1] - n; p++)
                    grad[3 * a + k] += rows[3 * p + k];
            }
        }
    }
    gdft_arena_free(mk);
    return bad ? -1 : 0;
}

int gdft_grad_1e(const gdft_job *job, const gdft_mol *m, const double *dens, const double *wdens, int nthreads,
    double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_mark mark = gdft_arena_mark();
    const gdft_cint *ci = job->ci;
    const int64_t n = m->nao, nn = n * n, shs[2] = { 0, m->nbas };
    double *ovlp = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *core = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *tmp = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *part = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
    int64_t *atom = gdft_take((size_t)n * sizeof(int64_t));
    if (!ovlp || !core || !tmp || !part || !atom) {
        gdft_arena_free(mark);
        return -1;
    }

    gdft_int_mat(ci->ipovlp, 0, gdft_query_work(ci->ipovlp, 2, m->atm, m->natm, m->bas, m->nbas, m->env), ovlp,
        m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->ipkin, 0, gdft_query_work(ci->ipkin, 2, m->atm, m->natm, m->bas, m->nbas, m->env), core,
        m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    gdft_int_mat(ci->ipnuc, 0, gdft_query_work(ci->ipnuc, 2, m->atm, m->natm, m->bas, m->nbas, m->env), tmp,
        m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
#pragma omp simd
    for (int64_t e = 0; e < 3 * nn; e++)
        core[e] += tmp[e];

    const int64_t *restrict ao_sh = m->ao_sh, *restrict sh_atm = m->sh_atm;
    int64_t *restrict at = atom;
#pragma omp simd
    for (int64_t mu = 0; mu < n; mu++)
        at[mu] = sh_atm[ao_sh[mu]];

    int status = gdft_exg_1e(n, m->natm, nthreads, core, ovlp, dens, wdens, atom, part);
    for (int e = 0; e < 3 * m->natm; e++)
        grad[e] += part[e];
    gdft_nuc_grad(ci->iprinv, 0, gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, m->env), part,
        m->ao_offs, dens, shs, n, m->env_len, m->atm, m->natm, m->bas, m->nbas, m->env, nthreads);
    for (int e = 0; e < 3 * m->natm; e++)
        grad[e] += part[e];
    status |= gdft_ecp_force(m, job->bl, dens, nthreads, grad);

    if (!status && job->nchg > 0 && ci->iprinv) {
        double *cenv = gdft_take((size_t)m->env_len * sizeof(double));
        double *cw = gdft_take((size_t)(3 * nn) * sizeof(double));
        if (!cenv || !cw) {
            gdft_arena_free(mark);
            return -1;
        }
        memcpy(cenv, m->env, (size_t)m->env_len * sizeof(double));
        const int64_t wi = gdft_query_work(ci->iprinv, 2, m->atm, m->natm, m->bas, m->nbas, cenv);
        for (int k = 0; k < job->nchg; k++) {
            cenv[4] = job->chg_xyz[3 * k + 0];
            cenv[5] = job->chg_xyz[3 * k + 1];
            cenv[6] = job->chg_xyz[3 * k + 2];
            memset(cw, 0, (size_t)(3 * nn) * sizeof(double));
            gdft_int_mat(ci->iprinv, 0, wi, cw, m->ao_offs, shs, shs, 0, 3, n, n, m->atm, m->natm, m->bas, m->nbas,
                cenv, nthreads);
            const double qk = job->chg_q[k];
            for (int c = 0; c < 3; c++)
                for (int64_t mu = 0; mu < n; mu++) {
                    const int64_t a = atom[mu];
                    double s = 0.0;
                    for (int64_t nu = 0; nu < n; nu++)
                        s += dens[mu * n + nu] * cw[c * nn + mu * n + nu];
                    grad[3 * a + c] -= 2.0 * qk * s;
                }
        }
    }
    gdft_arena_free(mark);
    return status ? -1 : 0;
}

static void grad_nuc_repulsion(const gdft_job *job, const gdft_mol *m, gdft_res *res, double *grad) {
    for (int a = 0; a < m->natm; a++) {
        const double ax = m->xyz_d[3 * a + 0], ay = m->xyz_d[3 * a + 1], az = m->xyz_d[3 * a + 2];
        const double za = (double)m->zval[a];
        double gx = 0.0, gy = 0.0, gz = 0.0;
#pragma omp simd reduction(+ : gx, gy, gz)
        for (int b = 0; b < m->natm; b++) {
            const double dx = ax - m->xyz_d[3 * b + 0], dy = ay - m->xyz_d[3 * b + 1], dz = az - m->xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double inv_r3 = b != a ? (za * (double)m->zval[b]) / (r2 * sqrt(r2)) : 0.0;
            gx -= inv_r3 * dx;
            gy -= inv_r3 * dy;
            gz -= inv_r3 * dz;
        }
        grad[3 * a + 0] += gx;
        grad[3 * a + 1] += gy;
        grad[3 * a + 2] += gz;
        for (int k = 0; k < job->nchg; k++) {
            const double dx = ax - job->chg_xyz[3 * k + 0];
            const double dy = ay - job->chg_xyz[3 * k + 1];
            const double dz = az - job->chg_xyz[3 * k + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double zqk = za * job->chg_q[k] / (r2 * sqrt(r2));
            grad[3 * a + 0] -= zqk * dx;
            grad[3 * a + 1] -= zqk * dy;
            grad[3 * a + 2] -= zqk * dz;
            if (res->chg_grad) {
                res->chg_grad[3 * k + 0] += zqk * dx;
                res->chg_grad[3 * k + 1] += zqk * dy;
                res->chg_grad[3 * k + 2] += zqk * dz;
            }
        }
        for (int c = 0; c < 3; c++)
            grad[3 * a + c] -= za * job->efield[c];
    }
}

static int grad_2e(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const double *const *occ_ptrs,
    const int64_t *nel, int ns, gdft_res *res, double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_func fs = *job->func;
    int status = 0;
    if (w->dfb) {
        const gdft_mark mark = gdft_arena_mark();
        double *two = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
        if (!two) {
            gdft_arena_free(mark);
            return -1;
        }
        status |= grad_df_stream(&w->df, job, m, w->schwarz, w->D, 1, occ_ptrs, nel, ns, fs.hyb_x, two);
        if (w->df_lr.store && fs.hyb_lr != 0.0)
            status |= grad_df_stream(&w->df_lr, job, m, w->schwarz, w->D, 0, occ_ptrs, nel, ns, fs.hyb_lr, two);
        if (!status && job->chk) {
            double *ref = gdft_take_zeros((size_t)(3 * m->natm) * sizeof(double));
            if (!ref) {
                gdft_arena_free(mark);
                return -1;
            }
            double worst = 0.0;
            void *state = job->chk->open(&w->tbls, job->ci, w->schwarz, fs.is_dft, job->nthreads);
            job->chk->grad(state, w->D, fs.hyb_x, 1, ref);
            job->chk->close(state);
            for (int i = 0; i < 3 * m->natm; i++)
                worst = fmax(worst, fabs(ref[i] - two[i]));
            res->gradchk_err = worst;
        }
        for (int i = 0; i < 3 * m->natm; i++)
            grad[i] += two[i];
        gdft_arena_free(mark);
    } else {
        job->ref->grad(w->ref, w->D, fs.hyb_x, 0, grad);
    }
    return status;
}

static int grad_xc(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const double *const *occ_ptrs, const int64_t *nel, int ns, double *grad) {
    GDFT_SPAN_FN("drv");
    const gdft_mark mark = gdft_arena_mark();
    const gdft_func fs = *job->func;
    const int nthreads = job->nthreads;
    const int64_t n = w->n;
    int64_t *fn_atm = gdft_take((size_t)n * sizeof(int64_t));
    for (int64_t mu = 0; mu < n; mu++)
        fn_atm[mu] = m->sh_atm[m->ao_sh[mu]];

    const int64_t *own_g = grid->blks + grid->nblk + 1;
    int status = gdft_xc_grad_mol(&m->xc_basis, &grid->xc_grid, &fs.xc, job->bl, ns, fs.level, m->natm, fn_atm, own_g,
        w->Ds_f, NULL, nel[ns - 1] ? occ_ptrs : NULL, nel, nthreads, grad);

    if (!status && m->natm > 1 && grid->npt > 0) {
        const int64_t np = grid->npt, nn_atm = (int64_t)m->natm * (int64_t)m->natm;
        const double *rad_wts = grid->wts + np, *inv_dist = grid->wts + 2 * np, *adj = inv_dist + nn_atm;
        const int nsig = ns == 1 ? 1 : 3;
        double *fields = gdft_take((size_t)(ns * 5 * np) * sizeof(double));
        double *rho = gdft_take((size_t)(ns * np) * sizeof(double));
        double *sig = gdft_take_zeros((size_t)(nsig * np) * sizeof(double));
        double *tau = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        double *exc = gdft_take_zeros((size_t)np * sizeof(double));
        double *vr = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        double *vs = gdft_take_zeros((size_t)(nsig * np) * sizeof(double));
        double *vt = gdft_take_zeros((size_t)(ns * np) * sizeof(double));
        status = gdft_xc_dens(&m->xc_basis, &grid->xc_grid, job->bl, ns, fs.level, w->Ds_f, nthreads, fields);
        if (!status) {
            for (int64_t p = 0; p < np; p++) {
                if (ns == 1) {
                    rho[p] = fields[p] > 0.0 ? fields[p] : 0.0;
                    if (fs.level) {
                        const double gx = fields[np + p], gy = fields[2 * np + p], gz = fields[3 * np + p];
                        sig[p] = gx * gx + gy * gy + gz * gz;
                    }
                    if (fs.level == 2)
                        tau[p] = fields[4 * np + p] > 0.0 ? fields[4 * np + p] : 0.0;
                } else {
                    rho[2 * p] = fields[p] > 0.0 ? fields[p] : 0.0;
                    rho[2 * p + 1] = fields[5 * np + p] > 0.0 ? fields[5 * np + p] : 0.0;
                    if (fs.level) {
                        const double gax = fields[np + p], gay = fields[2 * np + p], gaz = fields[3 * np + p];
                        const double gbx = fields[6 * np + p], gby = fields[7 * np + p], gbz = fields[8 * np + p];
                        sig[3 * p] = gax * gax + gay * gay + gaz * gaz;
                        sig[3 * p + 1] = gax * gbx + gay * gby + gaz * gbz;
                        sig[3 * p + 2] = gbx * gbx + gby * gby + gbz * gbz;
                    }
                    if (fs.level == 2) {
                        tau[2 * p] = fields[4 * np + p] > 0.0 ? fields[4 * np + p] : 0.0;
                        tau[2 * p + 1] = fields[9 * np + p] > 0.0 ? fields[9 * np + p] : 0.0;
                    }
                }
            }
            gdft_xc_eval(&fs.xc, ns, np, rho, sig, tau, exc, vr, vs, vt, nthreads);
            for (int64_t p = 0; p < np; p++)
                exc[p] *= ns == 1 ? rho[p] : (rho[2 * p] + rho[2 * p + 1]);
            gdft_becke_grad(grid->pts, own_g, rad_wts, np, m->xyz_f, m->natm, inv_dist, adj, 3, exc, grad, nthreads);
        }
    }
    gdft_arena_free(mark);
    return status;
}

int gdft_grad_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *mp, const gdft_grid *gp, gdft_res *res,
    double *mark) {
    GDFT_SPAN_FN("drv");
    const double run0 = *mark;
    const gdft_mark amark = gdft_arena_mark();
    const gdft_mol m = *mp;
    const gdft_func fs = *job->func;
    const int nthreads = job->nthreads;
    const gdft_blas bl = *job->bl;
    gdft_grid grid = { 0 };
    if (gp)
        grid = *gp;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int ns = m.nspin;
    GDFT_ASSUME(ns >= 1 && ns <= 2);
    const double occ = ns == 1 ? 2.0 : 1.0;
    const double s_occ = sqrt(occ);
    const int64_t nel[2] = { m.nel[0], m.nel[1] };

    double *occ_l = gdft_take((size_t)(ns * n * m.nocc + 1) * sizeof(double));
    const double *occ_ptrs[2] = { occ_l, occ_l + n * m.nocc };
    double *W = gdft_take_zeros((size_t)nn * sizeof(double));
    double *C_eps = gdft_take((size_t)(n * m.nocc + 1) * sizeof(double));
    double *grad = gdft_take_zeros((size_t)(3 * m.natm) * sizeof(double));

    for (int s = 0; s < ns; s++) {
        double *one = occ_l + s * n * m.nocc;
        for (int64_t mu = 0; mu < n; mu++)
            for (int64_t k = 0; k < nel[s]; k++) {
                const double c = w->C_f[(s * n + mu) * nmo + k];
                w->C_occ[mu * nel[s] + k] = c;
                C_eps[mu * nel[s] + k] = occ * w->eps[s * n + k] * c;
                one[mu * nel[s] + k] = s_occ * w->C[(s * n + mu) * nmo + k];
            }
        if (nel[s])
            bl.dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nel[s], 1.0, C_eps, nel[s], w->C_occ, nel[s], 1.0, W, n);
    }

    grad_nuc_repulsion(job, &m, res, grad);
    int status = gdft_grad_1e(job, &m, w->D_f, W, nthreads, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRAD1, mark);

    if (!status)
        status = grad_2e(w, job, &m, occ_ptrs, nel, ns, res, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRAD2, mark);

    if (fs.is_dft && !status)
        status = grad_xc(w, job, &m, &grid, occ_ptrs, nel, ns, grad);
    if (w->solv && !status)
        status = gdft_solv_grad(w->solv, &m, w->D_f, grad);
    lap_stage(res->stage_ms, GDFT_ST_GRADXC, mark);

    double gmax = 0.0;
    GDFT_SIMD_GCC(omp simd reduction(max : gmax))
    for (int i = 0; i < 3 * m.natm; i++) {
        const double ag = fabs(grad[i]);
        if (ag > gmax)
            gmax = ag;
    }
    res->grad_max = gmax;
    if (res->grad)
        memcpy(res->grad, grad, (size_t)(3 * m.natm) * sizeof(double));

    gdft_arena_free(amark);
    GDFT_INTERVAL("drv", "gdft_grad_run", run0, *mark);
    return status;
}
