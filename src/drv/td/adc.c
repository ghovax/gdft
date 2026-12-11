/* Matrix-free density-fitted strict EE-ADC(2) excitation energies via Löwdin doubles folding and Davidson. */
#include "gdft/gdft_arena.h"
#include "gdft/gdft_blas.h"
#include "gdft/gdft_excited.h"
#include "gdft/gdft_la.h"
#include "gdft/gdft_parallel.h"
#include "gdft/gdft_trc.h"
#include "gdft_drv.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

static const double _ADC_POLE_FLR = 1e-6;
static const double _ADC_PRECOND_FLR = 0.1;
static const double _ADC_ORTH_TOL = 1e-7;
static const double _ADC_STEP_CAP = 0.25;
static const double _ADC_DEFAULT_TOL = 1e-6;
static const double _ADC_DEG_TOL = 1e-5;
enum { _ADC_DEFAULT_MAXIT = 80, _ADC_DEFAULT_MACRO = 12, _ADC_QBLK = 64 };

typedef struct {
    const gdft_blas *bl;
    int64_t naux, o, v, dim;
    int triplet, nthreads, par_thr;
    double omega;
    const double *eps_o, *eps_v;
    const double *b_oo, *b_ov, *b_vv; /* (naux, o, o), (naux, o, v), (naux, v, v) */
    const double *b_ov_t;             /* (o, v, naux) contiguous for BLAS-3 pair dgemm */
    const double *s_oo, *s_vv;        /* (o, o), (v, v) */
    /* Pre-allocated arena scratch for zero hot-path malloc. */
    int64_t max_nvec;
    double *cp_buf;   /* (max_nvec, naux) */
    double *jy_buf;   /* (max_nvec, dim) */
    double *s1_buf;   /* (max_nvec, dim) */
    double *xkc_buf;  /* (max_nvec, dim) */
    double *by_buf;   /* (par_thr, o * o) */
    double *w_naux;   /* (naux, dim) */
    double *w_t;      /* (dim, naux) */
    double *z_tile;   /* (par_thr, dim * _ADC_QBLK) */
    double *z_naux;   /* (naux, dim) */
    double *vv_scr;   /* (par_thr, 4 * v * v) */
    double *ov_thr;   /* (par_thr, max_nvec * dim) */
    double *xkc_thr;  /* (par_thr, max_nvec * dim) */
} _adc2_ctx;

static inline double _safe_denom(double d) {
    if (fabs(d) >= _ADC_POLE_FLR)
        return d;
    return d >= 0.0 ? _ADC_POLE_FLR : -_ADC_POLE_FLR;
}

/* Matrix-free CIS / ADC(1) operator for fast initial guess. */
static int _adc2_cis_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    _adc2_ctx *c = (_adc2_ctx *)vctx;
    const gdft_blas *bl = c->bl;
    const int64_t naux = c->naux, o = c->o, v = c->v, dim = c->dim;
    const int par_thr = c->par_thr;

    for (int64_t iv = 0; iv < nvec; iv++) {
        const double *yv = x + iv * dim;
        double *ov = ax + iv * dim;
        for (int64_t i = 0; i < o; i++) {
            const double ei = c->eps_o[i];
            for (int64_t a = 0; a < v; a++)
                ov[i * v + a] = (c->eps_v[a] - ei) * yv[i * v + a];
        }
    }

    /* Singlet Coulomb: +2 * sum_P B_ov(P, ia) * (sum_jb B_ov(P, jb) Y(jb)) */
    if (!c->triplet) {
        double *cp = c->cp_buf;
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nvec, naux, dim, 1.0, x, dim, c->b_ov, dim, 0.0, cp, naux);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nvec, dim, naux, 2.0, cp, naux, c->b_ov, dim, 1.0, ax, dim);
    }

    /* Exchange: -sum_{P,j,b} B_oo(P, i, j) * Y(j, b) * B_vv(P, a, b) */
    const int64_t ov_sz = dim;
    memset(c->ov_thr, 0, (size_t)(par_thr * nvec * ov_sz) * sizeof(double));
    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *loc_ax = c->ov_thr + (int64_t)tid * nvec * ov_sz;
        double *tmp = c->vv_scr + (int64_t)tid * 4 * v * v; /* >= o * v since typically v >= o; guard below */
        double *use_tmp = (o * v <= 4 * v * v) ? tmp : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < naux; p++) {
            const double *boo_p = c->b_oo + p * o * o;
            const double *bvv_p = c->b_vv + p * v * v;
            for (int64_t iv = 0; iv < nvec; iv++) {
                const double *yv = x + iv * dim;
                double *ov = loc_ax + iv * dim;
                if (use_tmp) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, 1.0, boo_p, o, yv, v, 0.0, use_tmp, v);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, -1.0, use_tmp, v, bvv_p, v, 1.0, ov, v);
                } else {
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++) {
                            double acc = 0.0;
                            for (int64_t j = 0; j < o; j++) {
                                const double bij = boo_p[i * o + j];
                                for (int64_t b = 0; b < v; b++)
                                    acc += bij * yv[j * v + b] * bvv_p[a * v + b];
                            }
                            ov[i * v + a] -= acc;
                        }
                }
            }
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);

    for (int t = 0; t < par_thr; t++) {
        const double *loc = c->ov_thr + (int64_t)t * nvec * ov_sz;
        for (int64_t k = 0; k < nvec * ov_sz; k++)
            ax[k] += loc[k];
    }
    return 0;
}

/* Form W_t(i, a, P) = sum_c B_vv(P, a, c) Y(i, c) - sum_k B_oo(P, i, k) Y(k, a) into c->w_t. */
static void _adc2_build_w(const _adc2_ctx *c, const double *y) {
    const gdft_blas *bl = c->bl;
    const int64_t naux = c->naux, o = c->o, v = c->v;
    /* W1(i, P, a) = Y(i, c) * B_vv(P, a, c)^T in one wide BLAS-3 GEMM. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, naux * v, v, 1.0, y, v, c->b_vv, v, 0.0, c->w_naux, naux * v);
    /* W2(P, i, a) = B_oo(P, i, k) * Y(k, a) in one wide BLAS-3 GEMM. */
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, naux * o, v, o, 1.0, c->b_oo, o, y, v, 0.0, c->z_naux, v);
#pragma omp parallel for schedule(static) num_threads(c->nthreads)
    for (int64_t i = 0; i < o; i++) {
        const double *w1i = c->w_naux + i * naux * v;
        for (int64_t a = 0; a < v; a++) {
            double *dst = c->w_t + (i * v + a) * naux;
            for (int64_t p = 0; p < naux; p++)
                dst[p] = w1i[p * v + a] - c->z_naux[(p * o + i) * v + a];
        }
    }
}

/* Compute exact doubles norm squared ||r_2||^2 for a normalized singles vector y at shift omega. */
static double _adc2_r2_norm2(const _adc2_ctx *c, const double *y, double omega) {
    const gdft_blas *bl = c->bl;
    const int64_t naux = c->naux, o = c->o, v = c->v, vv = v * v;
    const int par_thr = c->par_thr;
    const int64_t npair = o * (o + 1) / 2;

    _adc2_build_w(c, y);

    double norm2 = 0.0;
    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr) reduction(+ : norm2)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *u_ij = c->vv_scr + (int64_t)tid * 4 * vv;
        double *u_ji = u_ij + vv;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t pidx = 0; pidx < npair; pidx++) {
            int64_t i = 0, rem = pidx;
            while (rem >= o - i) {
                rem -= (o - i);
                i++;
            }
            const int64_t j = i + rem;
            const double *wi = c->w_t + i * v * naux;
            const double *wj = c->w_t + j * v * naux;
            const double *bi = c->b_ov_t + i * v * naux;
            const double *bj = c->b_ov_t + j * v * naux;
            const double eij = c->eps_o[i] + c->eps_o[j] + omega;

            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, naux, 1.0, wi, naux, bj, naux, 0.0, u_ij, v);
            if (i != j)
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, naux, 1.0, wj, naux, bi, naux, 0.0, u_ji, v);
            else
                memcpy(u_ji, u_ij, (size_t)vv * sizeof(double));

            const double pair_w = (i == j) ? 1.0 : 2.0;
            double acc = 0.0;
            for (int64_t a = 0; a < v; a++) {
                const double ea = c->eps_v[a];
                for (int64_t b = 0; b < v; b++) {
                    const double d = _safe_denom(ea + c->eps_v[b] - eij);
                    const double u0 = u_ij[a * v + b];
                    const double u1 = u_ij[b * v + a];
                    const double u2 = u_ji[a * v + b];
                    const double u3 = u_ji[b * v + a];
                    const double inv_d2 = 1.0 / (d * d);
                    if (!c->triplet) {
                        /* Singlet: sum_ijab U_ijab * (2*U_ijab + 2*U_jiba - U_ijba - U_jiab) / d^2 */
                        acc += u0 * (2.0 * u0 + 2.0 * u3 - u1 - u2) * inv_d2;
                    } else {
                        /* Triplet: sum_ijab U_ijab * (2*U_ijab - U_ijba - U_jiab) / d^2 */
                        acc += u0 * (2.0 * u0 - u1 - u2) * inv_d2;
                    }
                }
            }
            norm2 += pair_w * acc;
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);
    return norm2;
}

/* Apply doubles-folded ADC(2) term -M_12 (D_2 - omega)^-1 M_21 Y to nvec vectors. */
/* Doubles-folded term: -M_12 (D_2 - omega)^-1 M_21 Y using wide BLAS-3 i-batched contractions.
 * When r2_out != NULL, computes exact ||r_2||^2 in the same pass. */
static void _adc2_doubles_fold_ex(const _adc2_ctx *c, int64_t nvec, const double *x, double *ax, double *r2_out) {
    const gdft_blas *bl = c->bl;
    const int64_t naux = c->naux, o = c->o, v = c->v, vv = v * v, dim = c->dim;
    const int par_thr = c->par_thr;
    const int64_t scr_blk = (2 * o * vv > 4 * vv) ? (2 * o * vv) : (4 * vv);
    const double *restrict ev = c->eps_v;
    const int trip = c->triplet;

    for (int64_t iv = 0; iv < nvec; iv++) {
        const double *yv = x + iv * dim;
        double *ov = ax + iv * dim;

        _adc2_build_w(c, yv);
        memset(c->z_naux, 0, (size_t)(naux * dim) * sizeof(double));
        double r2_sum = 0.0;
#ifdef _OPENMP
        const gdft_mark lmk = gdft_arena_mark();
        omp_lock_t *row_locks = gdft_take((size_t)o * sizeof(omp_lock_t));
        if (!row_locks) {
            gdft_arena_free(lmk);
            return;
        }
        for (int64_t l = 0; l < o; l++)
            omp_init_lock(&row_locks[l]);
#endif

        gdft_blas_clamp_enter(bl);
#pragma omp parallel num_threads(par_thr) reduction(+ : r2_sum)
        {
            const int tid = gdft_tid();
            double *ztile = c->z_tile + (int64_t)tid * dim * _ADC_QBLK;
            double *base = c->vv_scr + (int64_t)tid * scr_blk;
            double *u_all = base;
            double *v_all = u_all + o * vv;
            double *rt_i = u_all;
            double *rt_j = v_all;
#pragma omp for schedule(dynamic, 1)
            for (int64_t i = 0; i < o; i++) {
                const int64_t len = o - i;
                const int64_t lv = len * v;
                const double *wi = c->w_t + i * v * naux;
                const double *bi = c->b_ov_t + i * v * naux;
                const double *b_tail = c->b_ov_t + i * v * naux;
                const double *w_tail = c->w_t + i * v * naux;

                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, lv, naux, 1.0, wi, naux, b_tail, naux, 0.0, u_all, lv);
                if (len > 1) {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, (len - 1) * v, v, naux, 1.0,
                        w_tail + v * naux, naux, bi, naux, 0.0, v_all, v);
                }

                double loc_r2 = 0.0;
                for (int64_t dj = 0; dj < len; dj++) {
                    const int64_t j = i + dj;
                    const double eij = c->eps_o[i] + c->eps_o[j] + c->omega;
                    const int64_t joff = dj * v;
                    if (dj == 0) {
                        for (int64_t a0 = 0; a0 < v; a0 += 16) {
                            const int64_t a1 = (a0 + 16 < v) ? (a0 + 16) : v;
                            for (int64_t b0 = a0; b0 < v; b0 += 16) {
                                const int64_t b1 = (b0 + 16 < v) ? (b0 + 16) : v;
                                for (int64_t a = a0; a < a1; a++) {
                                    const double ea = ev[a] - eij;
                                    const int64_t bs = (b0 > a) ? b0 : a;
                                    for (int64_t b = bs; b < b1; b++) {
                                        const double inv_d = 1.0 / _safe_denom(ea + ev[b]);
                                        const double u0 = u_all[a * lv + b], u1 = u_all[b * lv + a];
                                        if (!trip) {
                                            const double r_ab = (u0 + u1) * inv_d;
                                            rt_i[a * lv + b] = r_ab;
                                            rt_i[b * lv + a] = r_ab;
                                            if (r2_out) loc_r2 += ((b == a) ? 0.5 : 1.0) * r_ab * r_ab;
                                        } else {
                                            const double r_ab = (u0 - u1) * inv_d;
                                            rt_i[a * lv + b] = r_ab;
                                            rt_i[b * lv + a] = -r_ab;
                                            if (r2_out && b != a) loc_r2 += r_ab * r_ab;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        const double *vj = v_all + (dj - 1) * vv;
                        double *rtj = rt_j + (dj - 1) * vv;
                        for (int64_t a0 = 0; a0 < v; a0 += 16) {
                            const int64_t a1 = (a0 + 16 < v) ? (a0 + 16) : v;
                            for (int64_t b0 = a0; b0 < v; b0 += 16) {
                                const int64_t b1 = (b0 + 16 < v) ? (b0 + 16) : v;
                                for (int64_t a = a0; a < a1; a++) {
                                    const double ea = ev[a] - eij;
                                    const int64_t bs = (b0 > a) ? b0 : a;
                                    for (int64_t b = bs; b < b1; b++) {
                                        const double inv_d = 1.0 / _safe_denom(ea + ev[b]);
                                        const double u0 = u_all[a * lv + joff + b];
                                        const double u1 = u_all[b * lv + joff + a];
                                        const double u2 = vj[a * v + b];
                                        const double u3 = vj[b * v + a];
                                        if (!trip) {
                                            const double s0 = u0 + u3, s1 = u1 + u2;
                                            const double riab = (2.0 * s0 - s1) * inv_d;
                                            const double rjab = (2.0 * s1 - s0) * inv_d;
                                            rt_i[a * lv + joff + b] = riab;
                                            rtj[a * v + b] = rjab;
                                            if (b != a) {
                                                rt_i[b * lv + joff + a] = rjab;
                                                rtj[b * v + a] = riab;
                                            }
                                            if (r2_out) {
                                                const double t0 = s0 * inv_d, t1 = s1 * inv_d;
                                                loc_r2 += (b == a) ? (t0 * t0)
                                                    : (t0 * (2.0 * t0 - t1) + t1 * (2.0 * t1 - t0));
                                            }
                                        } else {
                                            rt_i[a * lv + joff + b] = (2.0 * u0 - u1 - u2) * inv_d;
                                            rtj[a * v + b] = (2.0 * u2 - u3 - u0) * inv_d;
                                            if (b != a) {
                                                rt_i[b * lv + joff + a] = (2.0 * u1 - u0 - u3) * inv_d;
                                                rtj[b * v + a] = (2.0 * u3 - u2 - u1) * inv_d;
                                            }
                                            if (r2_out) {
                                                const double d0 = (u0 - u3) * inv_d, d1 = (u1 - u2) * inv_d;
                                                const double s0 = (u0 + u3 - u1 - u2) * inv_d;
                                                loc_r2 += ((b == a) ? 0.5 : 1.0) * (0.5 * (d0 * d0 + d1 * d1) + 0.5 * s0 * s0);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                r2_sum += loc_r2;

                /* Stream auxiliary panels directly in (qb, v) layout for unit-stride SIMD scatter into z_naux. */
                for (int64_t q0 = 0; q0 < naux; q0 += _ADC_QBLK) {
                    const int64_t qb = (q0 + _ADC_QBLK <= naux) ? _ADC_QBLK : (naux - q0);
                    const int64_t mv = (len - 1) * v;
                    bl->dgemm(ROW_MAJOR, TRANS, TRANS, qb, v, lv, 1.0,
                        b_tail + q0, naux, rt_i, lv, 0.0, ztile, v);
                    if (len > 1) {
                        bl->dgemm(ROW_MAJOR, TRANS, TRANS, qb, mv, v, 1.0,
                            bi + q0, naux, rt_j, v, 0.0, ztile + qb * v, mv);
                    }
#ifdef _OPENMP
                    omp_set_lock(&row_locks[i]);
#endif
                    for (int64_t dq = 0; dq < qb; dq++) {
                        double *dst = c->z_naux + (q0 + dq) * dim + i * v;
                        const double *src = ztile + dq * v;
                        for (int64_t a = 0; a < v; a++)
                            dst[a] += src[a];
                    }
#ifdef _OPENMP
                    omp_unset_lock(&row_locks[i]);
#endif
                    for (int64_t dj = 1; dj < len; dj++) {
                        const int64_t j = i + dj;
#ifdef _OPENMP
                        omp_set_lock(&row_locks[j]);
#endif
                        for (int64_t dq = 0; dq < qb; dq++) {
                            double *dst = c->z_naux + (q0 + dq) * dim + j * v;
                            const double *src = ztile + qb * v + dq * mv + (dj - 1) * v;
                            for (int64_t a = 0; a < v; a++)
                                dst[a] += src[a];
                        }
#ifdef _OPENMP
                        omp_unset_lock(&row_locks[j]);
#endif
                    }
                }
            }
        }
        gdft_blas_clamp_leave(bl);
#ifdef _OPENMP
        for (int64_t l = 0; l < o; l++)
            omp_destroy_lock(&row_locks[l]);
        gdft_arena_free(lmk);
#endif
        if (r2_out) r2_out[iv] = r2_sum;

        double *ov_thr = c->ov_thr;
        memset(ov_thr, 0, (size_t)(par_thr * dim) * sizeof(double));
        gdft_blas_clamp_enter(bl);
#pragma omp parallel num_threads(par_thr)
        {
            const int tid = gdft_tid();
            double *loc_ov = ov_thr + (int64_t)tid * dim;
#pragma omp for schedule(static)
            for (int64_t p = 0; p < naux; p++) {
                const double *zp = c->z_naux + p * dim;
                const double *bvv_p = c->b_vv + p * vv;
                const double *boo_p = c->b_oo + p * o * o;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, v, -1.0, zp, v, bvv_p, v, 1.0, loc_ov, v);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, 1.0, boo_p, o, zp, v, 1.0, loc_ov, v);
            }
        }
        gdft_blas_clamp_leave(bl);
        for (int t = 0; t < par_thr; t++) {
            const double *loc = ov_thr + (int64_t)t * dim;
            for (int64_t k = 0; k < dim; k++)
                ov[k] += loc[k];
        }
    }
}

static int _adc2_m11_matvec(_adc2_ctx *c, int64_t nvec, const double *x, double *ax) {
    const gdft_blas *bl = c->bl;
    const int64_t naux = c->naux, o = c->o, v = c->v, dim = c->dim, vv = v * v;
    const int par_thr = c->par_thr;
    const int64_t npair = o * (o + 1) / 2;

    if (nvec > c->max_nvec)
        return -1;

    /* 0th + 1st order (CIS) part into ax. */
    if (_adc2_cis_matvec(c, nvec, x, ax) != 0)
        return -1;

    /* 2nd-order self-energies: s_oo * Y + Y * s_vv^T. */
    for (int64_t iv = 0; iv < nvec; iv++) {
        const double *yv = x + iv * dim;
        double *ov = ax + iv * dim;
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, 1.0, c->s_oo, o, yv, v, 1.0, ov, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, yv, v, c->s_vv, v, 1.0, ov, v);
    }

    /* Prepare jY (singlet) and S1(k, c) = sum_{P,j,b} B_ov(P, k, b) Y(j, b) B_ov(P, j, c). */
    if (!c->triplet) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nvec, naux, dim, 1.0, x, dim, c->b_ov, dim, 0.0, c->cp_buf, naux);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nvec, dim, naux, 1.0, c->cp_buf, naux, c->b_ov, dim, 0.0, c->jy_buf, dim);
    }
    memset(c->ov_thr, 0, (size_t)(par_thr * nvec * dim) * sizeof(double));
    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *loc_s1 = c->ov_thr + (int64_t)tid * nvec * dim;
        double *by = c->by_buf + (int64_t)tid * o * o;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < naux; p++) {
            const double *bov_p = c->b_ov + p * dim;
            for (int64_t iv = 0; iv < nvec; iv++) {
                const double *yv = x + iv * dim;
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 1.0, bov_p, v, yv, v, 0.0, by, o);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, 1.0, by, o, bov_p, v, 1.0, loc_s1 + iv * dim, v);
            }
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);
    memset(c->s1_buf, 0, (size_t)(nvec * dim) * sizeof(double));
    for (int t = 0; t < par_thr; t++) {
        const double *loc = c->ov_thr + (int64_t)t * nvec * dim;
        for (int64_t k = 0; k < nvec * dim; k++)
            c->s1_buf[k] += loc[k];
    }

    /* 2nd-order particle-hole M2_ph: compute K_ik(a,c) ONCE per (i<=k) pair for all nvec vectors! */
    memset(c->ov_thr, 0, (size_t)(par_thr * nvec * dim) * sizeof(double));
    double *xkc_thr = c->xkc_thr;
    if (xkc_thr)
        memset(xkc_thr, 0, (size_t)(par_thr * nvec * dim) * sizeof(double));
    memset(c->xkc_buf, 0, (size_t)(nvec * dim) * sizeof(double));

    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *loc_ax = c->ov_thr + (int64_t)tid * nvec * dim;
        double *loc_xkc = xkc_thr ? (xkc_thr + (int64_t)tid * nvec * dim) : NULL;
        double *k_ik = c->vv_scr + (int64_t)tid * 4 * vv;
        double *t_ik = k_ik + vv;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t pidx = 0; pidx < npair; pidx++) {
            int64_t i = 0, rem = pidx;
            while (rem >= o - i) {
                rem -= (o - i);
                i++;
            }
            const int64_t k = i + rem;
            const double *bi = c->b_ov_t + i * v * naux;
            const double *bk = c->b_ov_t + k * v * naux;
            const double eik = c->eps_o[i] + c->eps_o[k];

            /* k_ik(a, c) = (ia | kc) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, naux, 1.0, bi, naux, bk, naux, 0.0, k_ik, v);

            if (!c->triplet) {
                /* t_ik(a, c) = tt[i, k, a, c] = (2*(ia|kc) - (ic|ka)) / (ei+ek-ea-ec) */
                for (int64_t a = 0; a < v; a++) {
                    const double ea = c->eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double inv_d = -1.0 / (ea + c->eps_v[b] - eik);
                        t_ik[a * v + b] = (2.0 * k_ik[a * v + b] - k_ik[b * v + a]) * inv_d;
                    }
                }
            } else {
                /* t_ik(a, c) = t2[k, i, a, c] = (ka|ic) / (ei+ek-ea-ec) = k_ik(c, a) / (ei+ek-ea-ec) */
                for (int64_t a = 0; a < v; a++) {
                    const double ea = c->eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double inv_d = -1.0 / (ea + c->eps_v[b] - eik);
                        t_ik[a * v + b] = k_ik[b * v + a] * inv_d;
                    }
                }
            }

            const double s_sgn = c->triplet ? 0.5 : -0.5;
            for (int64_t iv = 0; iv < nvec; iv++) {
                const double *yv = x + iv * dim;
                const double *s1v = c->s1_buf + iv * dim;
                double *oax = loc_ax + iv * dim;
                double *oxk = loc_xkc ? (loc_xkc + iv * dim) : NULL;

                /* Contract t_ik(a, c) with row k of jY and S1 -> row i of ax; and row i of Y -> row k of xkc. */
                for (int64_t a = 0; a < v; a++) {
                    double acc_ax = 0.0;
                    const double *trow = t_ik + a * v;
                    if (!c->triplet) {
                        const double *jyk = c->jy_buf + iv * dim + k * v;
                        const double *s1k = s1v + k * v;
                        for (int64_t b = 0; b < v; b++)
                            acc_ax += trow[b] * (jyk[b] - 0.5 * s1k[b]);
                    } else {
                        const double *s1k = s1v + k * v;
                        for (int64_t b = 0; b < v; b++)
                            acc_ax += 0.5 * trow[b] * s1k[b];
                    }
                    oax[i * v + a] += acc_ax;
                }
                if (oxk) {
                    const double *yi = yv + i * v;
                    for (int64_t b = 0; b < v; b++) {
                        double acc_x = 0.0;
                        for (int64_t a = 0; a < v; a++)
                            acc_x += t_ik[a * v + b] * yi[a];
                        oxk[k * v + b] += acc_x;
                    }
                }

                if (i != k) {
                    /* Transpose pair (k, i): t_ki(a, c) = t_ik(c, a)! */
                    for (int64_t a = 0; a < v; a++) {
                        double acc_ax = 0.0;
                        if (!c->triplet) {
                            const double *jyi = c->jy_buf + iv * dim + i * v;
                            const double *s1i = s1v + i * v;
                            for (int64_t b = 0; b < v; b++)
                                acc_ax += t_ik[b * v + a] * (jyi[b] - 0.5 * s1i[b]);
                        } else {
                            const double *s1i = s1v + i * v;
                            for (int64_t b = 0; b < v; b++)
                                acc_ax += 0.5 * t_ik[b * v + a] * s1i[b];
                        }
                        oax[k * v + a] += acc_ax;
                    }
                    if (oxk) {
                        const double *yk = yv + k * v;
                        for (int64_t b = 0; b < v; b++) {
                            double acc_x = 0.0;
                            for (int64_t a = 0; a < v; a++)
                                acc_x += t_ik[b * v + a] * yk[a];
                            oxk[i * v + b] += acc_x;
                        }
                    }
                }
                (void)s_sgn;
            }
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);

    for (int t = 0; t < par_thr; t++) {
        const double *loc = c->ov_thr + (int64_t)t * nvec * dim;
        for (int64_t k = 0; k < nvec * dim; k++)
            ax[k] += loc[k];
        if (xkc_thr) {
            const double *lx = xkc_thr + (int64_t)t * nvec * dim;
            for (int64_t k = 0; k < nvec * dim; k++)
                c->xkc_buf[k] += lx[k];
        }
    }

    /* Finish Xkc back-contractions into ax:
     * Singlet: +sum_P B_ov(P, ia) * (sum_kc B_ov(P, kc) Xkc(kc)) - 0.5 * sum_{P,k,c} B_ov(P, k, a) Xkc(k, c) B_ov(P, i, c)
     * Triplet: +0.5 * sum_{P,k,c} B_ov(P, k, a) Xkc(k, c) B_ov(P, i, c) */
    if (!c->triplet) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nvec, naux, dim, 1.0, c->xkc_buf, dim, c->b_ov, dim, 0.0, c->cp_buf, naux);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nvec, dim, naux, 1.0, c->cp_buf, naux, c->b_ov, dim, 1.0, ax, dim);
    }
    const double x_wt = c->triplet ? 0.5 : -0.5;
    memset(c->ov_thr, 0, (size_t)(par_thr * nvec * dim) * sizeof(double));
    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *loc_ax = c->ov_thr + (int64_t)tid * nvec * dim;
        double *by = c->by_buf + (int64_t)tid * o * o;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int64_t p = 0; p < naux; p++) {
            const double *bov_p = c->b_ov + p * dim;
            for (int64_t iv = 0; iv < nvec; iv++) {
                const double *xkc = c->xkc_buf + iv * dim;
                /* by(i, k) = sum_c B_ov(P, i, c) * Xkc(k, c) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 1.0, bov_p, v, xkc, v, 0.0, by, o);
                /* loc_ax(i, a) += x_wt * sum_k by(i, k) * B_ov(P, k, a) */
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, o, x_wt, by, o, bov_p, v, 1.0, loc_ax + iv * dim, v);
            }
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);
    for (int t = 0; t < par_thr; t++) {
        const double *loc = c->ov_thr + (int64_t)t * nvec * dim;
        for (int64_t k = 0; k < nvec * dim; k++)
            ax[k] += loc[k];
    }

    return 0;
}

static int _adc2_eff_matvec(void *vctx, int64_t nvec, const double *x, double *ax) {
    _adc2_ctx *c = (_adc2_ctx *)vctx;
    if (_adc2_m11_matvec(c, nvec, x, ax) != 0)
        return -1;
    _adc2_doubles_fold_ex(c, nvec, x, ax, NULL);
    return 0;
}

static int _adc2_build_self_energy(_adc2_ctx *ctx, double *s_oo, double *s_vv, double *diag) {
    const gdft_blas *bl = ctx->bl;
    const int64_t o = ctx->o, v = ctx->v, vv = v * v, dim = ctx->dim, naux = ctx->naux;
    const int par_thr = ctx->par_thr;
    const double *eo = ctx->eps_o, *eps_virt = ctx->eps_v;
    const double *b_ov_t = ctx->b_ov_t;
    double *svv_thr = gdft_take_zeros((size_t)(par_thr * vv) * sizeof(double));
    if (!ctx->cp_buf || !ctx->jy_buf || !ctx->s1_buf || !ctx->xkc_buf || !ctx->by_buf ||
        !ctx->w_naux || !ctx->w_t || !ctx->z_tile || !ctx->z_naux || !ctx->vv_scr ||
        !ctx->ov_thr || !ctx->xkc_thr || !svv_thr) {
        return -1;
    }

    /* Precompute 2nd-order self-energies s_oo and s_vv in O(N_aux O^2 V^2) without O^2 V^2 RAM. */
    const int64_t npair = o * (o + 1) / 2;
    memset(ctx->w_t, 0, (size_t)(dim * naux) * sizeof(double));
#ifdef _OPENMP
    const gdft_mark lmk = gdft_arena_mark();
    omp_lock_t *row_locks = gdft_take((size_t)o * sizeof(omp_lock_t));
    if (!row_locks) {
        gdft_arena_free(lmk);
        return -1;
    }
    for (int64_t l = 0; l < o; l++)
        omp_init_lock(&row_locks[l]);
#endif
    if (par_thr > 1)
        gdft_blas_clamp_enter(bl);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_thr)
#endif
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        double *l_svv = svv_thr + (int64_t)tid * vv;
        double *ztile = ctx->z_tile + (int64_t)tid * dim * _ADC_QBLK;
        double *k_ij = ctx->vv_scr + (int64_t)tid * 4 * vv;
        double *tt_ij = k_ij + vv;
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t pidx = 0; pidx < npair; pidx++) {
            int64_t i = 0, rem = pidx;
            while (rem >= o - i) {
                rem -= (o - i);
                i++;
            }
            const int64_t j = i + rem;
            const double *bi = b_ov_t + i * v * naux;
            const double *bj = b_ov_t + j * v * naux;
            const double eij = eo[i] + eo[j];
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, naux, 1.0, bi, naux, bj, naux, 0.0, k_ij, v);
            for (int64_t a = 0; a < v; a++) {
                const double ea = eps_virt[a];
                for (int64_t b = 0; b < v; b++) {
                    const double inv_d = -1.0 / (ea + eps_virt[b] - eij);
                    tt_ij[a * v + b] = (2.0 * k_ij[a * v + b] - k_ij[b * v + a]) * inv_d;
                }
            }
            /* s_vv(a, b) -= 0.5 * sum_c [tt_ij(a, c) * k_ij(b, c) + (i!=j ? tt_ij(c, a) * k_ij(c, b) : 0)] */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, v, -0.5, tt_ij, v, k_ij, v, 1.0, l_svv, v);
            if (i != j)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, v, -0.5, tt_ij, v, k_ij, v, 1.0, l_svv, v);
            /* Stream T_t(i, a, P) += sum_b tt_ij(a, b) * B_ov_t(j, b, P) into shared ctx->w_t. */
            for (int64_t q0 = 0; q0 < naux; q0 += _ADC_QBLK) {
                const int64_t qb = (q0 + _ADC_QBLK <= naux) ? _ADC_QBLK : (naux - q0);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, qb, v, 1.0,
                    tt_ij, v, bj + q0, naux, 0.0, ztile, qb);
#ifdef _OPENMP
                omp_set_lock(&row_locks[i]);
#endif
                for (int64_t a = 0; a < v; a++) {
                    double *dst = ctx->w_t + (i * v + a) * naux + q0;
                    const double *src = ztile + a * qb;
                    for (int64_t dq = 0; dq < qb; dq++)
                        dst[dq] += src[dq];
                }
#ifdef _OPENMP
                omp_unset_lock(&row_locks[i]);
#endif
                if (i != j) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, qb, v, 1.0,
                        tt_ij, v, bi + q0, naux, 0.0, ztile, qb);
#ifdef _OPENMP
                    omp_set_lock(&row_locks[j]);
#endif
                    for (int64_t a = 0; a < v; a++) {
                        double *dst = ctx->w_t + (j * v + a) * naux + q0;
                        const double *src = ztile + a * qb;
                        for (int64_t dq = 0; dq < qb; dq++)
                            dst[dq] += src[dq];
                    }
#ifdef _OPENMP
                    omp_unset_lock(&row_locks[j]);
#endif
                }
            }
        }
    }
    if (par_thr > 1)
        gdft_blas_clamp_leave(bl);
#ifdef _OPENMP
    for (int64_t l = 0; l < o; l++)
        omp_destroy_lock(&row_locks[l]);
    gdft_arena_free(lmk);
#endif
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v * naux, -0.5, ctx->w_t, v * naux, b_ov_t, v * naux, 0.0, s_oo, o);
    for (int64_t i = 0; i < o; i++) {
        s_oo[i * o + i] *= 2.0;
        for (int64_t l = i + 1; l < o; l++) {
            const double sym = s_oo[i * o + l] + s_oo[l * o + i];
            s_oo[i * o + l] = sym;
            s_oo[l * o + i] = sym;
        }
    }
    for (int t = 0; t < par_thr; t++)
        for (int64_t e = 0; e < vv; e++)
            s_vv[e] += svv_thr[(int64_t)t * vv + e];
    for (int64_t a = 0; a < v; a++) {
        s_vv[a * v + a] *= 2.0;
        for (int64_t b = a + 1; b < v; b++) {
            const double sym = s_vv[a * v + b] + s_vv[b * v + a];
            s_vv[a * v + b] = sym;
            s_vv[b * v + a] = sym;
        }
    }

    /* Approximate diagonal for Davidson preconditioner: eps_a - eps_i + s_oo[i,i] + s_vv[a,a]. */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            diag[i * v + a] = (eps_virt[a] - eo[i]) + s_oo[i * o + i] + s_vv[a * v + a];

    return 0;
}

static int _adc2_cis_init(_adc2_ctx *ctx, const double *diag, int64_t nblk, int64_t maxsub,
    int maxit, double *init_g, int8_t *used, double *evals, double *evecs) {
    const int64_t dim = ctx->dim;
    for (int64_t k = 0; k < nblk; k++) {
        int64_t best = -1;
        for (int64_t e = 0; e < dim; e++)
            if (!used[e] && (best < 0 || diag[e] < diag[best]))
                best = e;
        if (best >= 0) {
            used[best] = 1;
            init_g[k * dim + best] = 1.0;
        }
    }
    gdft_dav_cfg dcfg = {
        .nroots = nblk,
        .ntrack = nblk,
        .maxsub = maxsub,
        .maxit = maxit,
        .tol = 1e-4,
        .precond_flr = _ADC_PRECOND_FLR,
        .orth_tol = _ADC_ORTH_TOL,
        .probe_tol = 0.0,
        .use_max_norm = 0,
        .nthreads = ctx->nthreads,
        .on_iter = NULL,
        .on_iter_ctx = NULL,
    };
    int nconv_cis = 0;
    return gdft_krylov_davidson(ctx->bl, dim, _adc2_cis_matvec, ctx, diag, init_g, nblk, &dcfg,
        evals, evecs, NULL, &nconv_cis);
}

static int _adc2_block_dav(_adc2_ctx *ctx, const double *diag, int64_t nstates, int64_t nblk,
    int64_t maxsub, int maxit, double conv_tol, double *init_g, double *evals, double *evecs) {
    const int64_t dim = ctx->dim;
    double w_avg = 0.0;
    for (int64_t k = 0; k < nstates; k++)
        w_avg += evals[k];
    w_avg /= (double)nstates;
    ctx->omega = w_avg;
    gdft_dav_cfg dcfg = {
        .nroots = nblk,
        .ntrack = nblk,
        .maxsub = maxsub,
        .maxit = maxit,
        .tol = (conv_tol * 5e3 < 5e-3) ? 5e-3 : conv_tol * 5e3,
        .precond_flr = _ADC_PRECOND_FLR,
        .orth_tol = _ADC_ORTH_TOL,
        .probe_tol = 0.0,
        .use_max_norm = 0,
        .nthreads = ctx->nthreads,
        .on_iter = NULL,
        .on_iter_ctx = NULL,
    };
    memcpy(init_g, evecs, (size_t)(nblk * dim) * sizeof(double));
    int nconv_blk = 0;
    return gdft_krylov_davidson(ctx->bl, dim, _adc2_eff_matvec, ctx, diag, init_g, nblk, &dcfg,
        evals, evecs, NULL, &nconv_blk);
}

static int _adc2_ortho_one(int64_t dim, int64_t nsub, const double *V, double *w) {
    for (int pass = 0; pass < 2; pass++) {
        for (int64_t j = 0; j < nsub; j++) {
            const double *vj = V + j * dim;
            double dot = 0.0;
            for (int64_t i = 0; i < dim; i++) dot += vj[i] * w[i];
            for (int64_t i = 0; i < dim; i++) w[i] -= dot * vj[i];
        }
    }
    double n2 = 0.0;
    for (int64_t i = 0; i < dim; i++) n2 += w[i] * w[i];
    if (n2 <= _ADC_ORTH_TOL * _ADC_ORTH_TOL) return 0;
    const double inv = 1.0 / sqrt(n2);
    for (int64_t i = 0; i < dim; i++) w[i] *= inv;
    return 1;
}

static int _adc2_newton_roots(_adc2_ctx *ctx, const double *diag, int64_t nstates, int64_t nblk,
    int maxit, int max_macro, double conv_tol, const double *evals, const double *evecs,
    double *init_g, double *cur_evals, double *cur_evecs, double *exc_out,
    double *final_vecs, double *final_r2, int *all_conv) {
    (void)init_g;
    const gdft_blas *bl = ctx->bl;
    const int64_t dim = ctx->dim;
    const int64_t max_sub = (nblk + 24 < dim) ? (nblk + 24) : dim;
    const gdft_mark mk = gdft_arena_mark();
    double *V = gdft_take((size_t)(max_sub * dim) * sizeof(double));
    double *MV = gdft_take((size_t)(max_sub * dim) * sizeof(double));
    double *FV = gdft_take((size_t)(max_sub * dim) * sizeof(double));
    double *Hsub = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
    double *Zsub = gdft_take((size_t)(max_sub * max_sub) * sizeof(double));
    double *esub = gdft_take((size_t)max_sub * sizeof(double));
    double *tmp_v = gdft_take((size_t)(nblk * dim) * sizeof(double));
    double *tmp_mv = gdft_take((size_t)(nblk * dim) * sizeof(double));
    double *yk = gdft_take((size_t)dim * sizeof(double));
    double *ayk = gdft_take((size_t)dim * sizeof(double));
    double *rk = gdft_take((size_t)dim * sizeof(double));
    if (!V || !MV || !FV || !Hsub || !Zsub || !esub || !tmp_v || !tmp_mv || !yk || !ayk || !rk) {
        gdft_arena_free(mk);
        return -1;
    }

    *all_conv = 1;
    for (int64_t k = 0; k < nstates; k++) {
        if (k > 0 && fabs(evals[k] - evals[k - 1]) < _ADC_DEG_TOL &&
            fabs(cur_evals[k] - exc_out[k - 1]) < conv_tol * 10.0) {
            exc_out[k] = cur_evals[k];
            memcpy(final_vecs + k * dim, cur_evecs + k * dim, (size_t)dim * sizeof(double));
            final_r2[k] = _adc2_r2_norm2(ctx, final_vecs + k * dim, exc_out[k]);
            continue;
        }
        const int64_t k_roots = (k + 1 <= nblk) ? (k + 1) : nblk;
        int64_t nsub = 0;
        for (int64_t j = 0; j < k_roots; j++) {
            const double *src = (j < k) ? (final_vecs + j * dim) : (evecs + j * dim);
            memcpy(V + nsub * dim, src, (size_t)dim * sizeof(double));
            if (_adc2_ortho_one(dim, nsub, V, V + nsub * dim)) nsub++;
        }
        if (_adc2_m11_matvec(ctx, nsub, V, MV) != 0) { gdft_arena_free(mk); return -1; }

        double wk = evals[k];
        int root_conv = 0;
        double r2n = 0.0;
        int64_t ndone_f = 0;

        for (int mac = 0; mac < max_macro && !root_conv; mac++) {
            ctx->omega = wk;
            double lam = wk, rn = 1.0;
            int inner_ok = 0;
            for (int it = 0; it < maxit; it++) {
                if (nsub > ndone_f) {
                    const int64_t nnew = nsub - ndone_f;
                    memset(FV + ndone_f * dim, 0, (size_t)(nnew * dim) * sizeof(double));
                    double *r2_ptr = (it == 0 && nnew == k_roots) ? NULL : NULL;
                    _adc2_doubles_fold_ex(ctx, nnew, V + ndone_f * dim, FV + ndone_f * dim, r2_ptr);
                    ndone_f = nsub;
                }
                /* Hsub = V * (MV + FV)^T */
                for (int64_t j = 0; j < nsub; j++) {
                    for (int64_t i = 0; i < dim; i++)
                        rk[i] = MV[j * dim + i] + FV[j * dim + i];
                    for (int64_t r = 0; r <= j; r++) {
                        double dot = 0.0;
                        const double *vr = V + r * dim;
                        for (int64_t i = 0; i < dim; i++) dot += vr[i] * rk[i];
                        Hsub[r * nsub + j] = dot;
                        Hsub[j * nsub + r] = dot;
                    }
                }
                if (gdft_eigh_cols(bl, nsub, Hsub, esub, Zsub) != 0) { gdft_arena_free(mk); return -1; }
                lam = esub[k];
                /* Form Ritz vector yk = V^T * Zsub[:, k] and ayk = (MV + FV)^T * Zsub[:, k] */
                memset(yk, 0, (size_t)dim * sizeof(double));
                memset(ayk, 0, (size_t)dim * sizeof(double));
                for (int64_t j = 0; j < nsub; j++) {
                    const double zjk = Zsub[j * nsub + k];
                    const double *vj = V + j * dim, *mvj = MV + j * dim, *fvj = FV + j * dim;
                    for (int64_t i = 0; i < dim; i++) {
                        yk[i] += zjk * vj[i];
                        ayk[i] += zjk * (mvj[i] + fvj[i]);
                    }
                }
                double rn2 = 0.0;
                for (int64_t i = 0; i < dim; i++) {
                    const double ri = ayk[i] - lam * yk[i];
                    rk[i] = ri;
                    rn2 += ri * ri;
                }
                rn = sqrt(rn2);
                const double dw_cur = fabs(lam - wk);
                const double tgt_tol = (0.15 * dw_cur > conv_tol) ? (0.15 * dw_cur < 1e-3 ? 0.15 * dw_cur : 1e-3) : conv_tol;
                if (rn <= tgt_tol) {
                    inner_ok = (rn <= conv_tol) ? 1 : 0;
                    break;
                }
                if (nsub >= max_sub) {
                    /* Collapse subspace to k_roots Ritz vectors preserving MV! */
                    for (int64_t r = 0; r < k_roots; r++) {
                        memset(tmp_v + r * dim, 0, (size_t)dim * sizeof(double));
                        memset(tmp_mv + r * dim, 0, (size_t)dim * sizeof(double));
                        for (int64_t j = 0; j < nsub; j++) {
                            const double zjr = Zsub[j * nsub + r];
                            const double *vj = V + j * dim, *mvj = MV + j * dim;
                            for (int64_t i = 0; i < dim; i++) {
                                tmp_v[r * dim + i] += zjr * vj[i];
                                tmp_mv[r * dim + i] += zjr * mvj[i];
                            }
                        }
                    }
                    memcpy(V, tmp_v, (size_t)(k_roots * dim) * sizeof(double));
                    memcpy(MV, tmp_mv, (size_t)(k_roots * dim) * sizeof(double));
                    nsub = k_roots;
                    ndone_f = 0;
                    continue;
                }
                /* Precondition residual of root k ONLY and append 1 vector! */
                double *wn = V + nsub * dim;
                for (int64_t i = 0; i < dim; i++) {
                    double den = diag[i] - lam;
                    if (fabs(den) < _ADC_PRECOND_FLR) den = (den >= 0.0) ? _ADC_PRECOND_FLR : -_ADC_PRECOND_FLR;
                    wn[i] = rk[i] / den;
                }
                if (!_adc2_ortho_one(dim, nsub, V, wn)) break;
                if (_adc2_m11_matvec(ctx, 1, wn, MV + nsub * dim) != 0) { gdft_arena_free(mk); return -1; }
                nsub++;
            }

            /* Collapse to k_roots Ritz vectors (preserving MV for FREE!) */
            for (int64_t r = 0; r < k_roots; r++) {
                cur_evals[r] = esub[r];
                memset(tmp_v + r * dim, 0, (size_t)dim * sizeof(double));
                memset(tmp_mv + r * dim, 0, (size_t)dim * sizeof(double));
                for (int64_t j = 0; j < nsub; j++) {
                    const double zjr = Zsub[j * nsub + r];
                    const double *vj = V + j * dim, *mvj = MV + j * dim;
                    for (int64_t i = 0; i < dim; i++) {
                        tmp_v[r * dim + i] += zjr * vj[i];
                        tmp_mv[r * dim + i] += zjr * mvj[i];
                    }
                }
                memcpy(cur_evecs + r * dim, tmp_v + r * dim, (size_t)dim * sizeof(double));
            }
            const double dw = lam - wk;
            /* Compute exact r2n (needed for Newton step & final oscillator strength). */
            r2n = _adc2_r2_norm2(ctx, yk, wk);
            if (fabs(dw) <= conv_tol && inner_ok) {
                wk = lam;
                root_conv = 1;
                break;
            }
            double step = dw / (1.0 + r2n);
            if (step > _ADC_STEP_CAP) step = _ADC_STEP_CAP;
            else if (step < -_ADC_STEP_CAP) step = -_ADC_STEP_CAP;
            wk += step;
            memcpy(V, tmp_v, (size_t)(k_roots * dim) * sizeof(double));
            memcpy(MV, tmp_mv, (size_t)(k_roots * dim) * sizeof(double));
            nsub = k_roots;
            ndone_f = 0;
        }
        if (!root_conv) *all_conv = 0;
        exc_out[k] = wk;
        memcpy(final_vecs + k * dim, yk, (size_t)dim * sizeof(double));
        final_r2[k] = r2n;
    }
    gdft_arena_free(mk);
    return 0;
}

static int _adc2_alloc_ctx(_adc2_ctx *ctx, const gdft_blas *bl, int64_t naux, int64_t o, int64_t v,
    int triplet, int nth, int par_thr, int64_t max_nvec, const double *eo, const double *eps_virt,
    const double *b_oo, const double *b_ov, const double *b_vv, const double *b_ov_t,
    double *s_oo, double *s_vv) {
    const int64_t dim = o * v, vv = v * v;
    memset(ctx, 0, sizeof(*ctx));
    /* Allocate all matvec scratch ONCE from arena (zero hot-path malloc). */
    ctx->bl = bl;
    ctx->naux = naux;
    ctx->o = o;
    ctx->v = v;
    ctx->dim = dim;
    ctx->triplet = triplet;
    ctx->nthreads = nth;
    ctx->par_thr = par_thr;
    ctx->eps_o = eo;
    ctx->eps_v = eps_virt;
    ctx->b_oo = b_oo;
    ctx->b_ov = b_ov;
    ctx->b_vv = b_vv;
    ctx->b_ov_t = b_ov_t;
    ctx->s_oo = s_oo;
    ctx->s_vv = s_vv;
    ctx->max_nvec = max_nvec;
    ctx->cp_buf = gdft_take((size_t)(max_nvec * naux) * sizeof(double));
    ctx->jy_buf = gdft_take((size_t)(max_nvec * dim) * sizeof(double));
    ctx->s1_buf = gdft_take((size_t)(max_nvec * dim) * sizeof(double));
    ctx->xkc_buf = gdft_take((size_t)(max_nvec * dim) * sizeof(double));
    ctx->by_buf = gdft_take((size_t)(par_thr * o * o) * sizeof(double));
    ctx->w_naux = gdft_take((size_t)(naux * dim) * sizeof(double));
    ctx->w_t = gdft_take((size_t)(dim * naux) * sizeof(double));
    ctx->z_tile = gdft_take((size_t)(par_thr * dim * _ADC_QBLK) * sizeof(double));
    ctx->z_naux = gdft_take((size_t)(naux * dim) * sizeof(double));
    const int64_t scr_blk = (2 * o * vv > 4 * vv) ? (2 * o * vv) : (4 * vv);
    ctx->vv_scr = gdft_take((size_t)(par_thr * scr_blk) * sizeof(double));
    ctx->ov_thr = gdft_take((size_t)(par_thr * max_nvec * dim) * sizeof(double));
    ctx->xkc_thr = gdft_take((size_t)(par_thr * max_nvec * dim) * sizeof(double));
    if (!ctx->cp_buf || !ctx->jy_buf || !ctx->s1_buf || !ctx->xkc_buf || !ctx->by_buf || !ctx->w_naux
        || !ctx->w_t || !ctx->z_tile || !ctx->z_naux || !ctx->vv_scr || !ctx->ov_thr || !ctx->xkc_thr)
        return -1;
    return 0;
}

static void _adc2_trans_props(const gdft_blas *bl, int64_t n, int64_t o, int64_t v, int64_t nstates,
    int nth, int triplet, const double *co, const double *c_virt, const double *dip_ao,
    const double *exc_out, const double *final_vecs, const double *final_r2,
    double *osc_out, double *tdip_out) {
    /* Optional 1st-order transition dipoles and oscillator strengths (normalized by 1/sqrt(1 + ||r2||^2)). */
    if (osc_out || tdip_out) {
        double *td = tdip_out ? tdip_out : gdft_take_zeros((size_t)(3 * nstates) * sizeof(double));
        if (td && dip_ao && !triplet) {
            if (gdft_exg_tmom(bl, n, o, v, nstates, nth, co, c_virt, dip_ao, 0, final_vecs, M_SQRT2, td) == 0) {
                for (int64_t k = 0; k < nstates; k++) {
                    const double scl = 1.0 / sqrt(1.0 + final_r2[k]);
                    td[3 * k + 0] *= scl;
                    td[3 * k + 1] *= scl;
                    td[3 * k + 2] *= scl;
                    if (osc_out) {
                        const double d2 = td[3 * k + 0] * td[3 * k + 0] + td[3 * k + 1] * td[3 * k + 1] + td[3 * k + 2] * td[3 * k + 2];
                        osc_out[k] = (2.0 / 3.0) * exc_out[k] * d2;
                    }
                }
            }
        } else {
            if (tdip_out)
                memset(tdip_out, 0, (size_t)(3 * nstates) * sizeof(double));
            if (osc_out)
                memset(osc_out, 0, (size_t)nstates * sizeof(double));
        }
    }

}

int gdft_adc2_df(const void *blas, int64_t naux, int64_t n, int64_t nocc, int64_t nvirt,
    int nthreads, const double *facs, const double *c_occ, const double *c_virt,
    const double *eps_occ, const double *eps_virt, const double *dip_ao,
    const gdft_adc2_cfg *cfg, double *exc_out, double *amps_out,
    double *osc_out, double *tdip_out, double *r2_norm_out, int *conv_out) {
    GDFT_SPAN_STAGE(sp, "excited", "adc2_df");
    if (!blas || !facs || !c_occ || !c_virt || !eps_occ || !eps_virt || !cfg || !exc_out)
        return -1;
    if (naux <= 0 || n <= 0 || nocc <= 0 || nvirt <= 0 || cfg->nstates <= 0)
        return -1;
    const int frozen = cfg->frozen > 0 ? cfg->frozen : 0;
    if (frozen >= nocc)
        return -1;

    const gdft_blas *bl = (const gdft_blas *)blas;
    const int64_t o = nocc - frozen;
    const int64_t v = nvirt;
    const int64_t dim = o * v;
    const int64_t nstates = cfg->nstates <= dim ? cfg->nstates : dim;
    const int nth = nthreads > 0 ? nthreads : 1;
    const int par_thr = (nth > 1) ? nth : 1;
    const int maxit = cfg->max_cycle > 0 ? cfg->max_cycle : _ADC_DEFAULT_MAXIT;
    const int max_macro = cfg->max_macro > 0 ? cfg->max_macro : _ADC_DEFAULT_MACRO;
    const double conv_tol = cfg->conv_tol > 0.0 ? cfg->conv_tol : _ADC_DEFAULT_TOL;
    const int64_t nblk = (nstates + 2 <= dim) ? (nstates + 2) : dim;
    const int64_t max_nvec = (nblk * 2 < 16) ? 16 : nblk * 2;
    const int64_t vv = v * v;

    const gdft_mark am = gdft_arena_mark();
    int status = 0;

    /* Extract contiguous active occupied MO slice (n, o) if frozen > 0. */
    double *c_act = NULL;
    if (frozen > 0) {
        c_act = gdft_take((size_t)(n * o) * sizeof(double));
        if (!c_act) {
            gdft_arena_free(am);
            return -1;
        }
        for (int64_t mu = 0; mu < n; mu++)
            memcpy(c_act + mu * o, c_occ + mu * nocc + frozen, (size_t)o * sizeof(double));
    }
    const double *co = c_act ? c_act : c_occ;
    const double *eo = eps_occ + frozen;

    /* Build MO 3-center DF factors B_oo, B_ov, B_vv. */
    double *b_oo = gdft_take((size_t)(naux * o * o) * sizeof(double));
    double *b_ov = gdft_take((size_t)(naux * dim) * sizeof(double));
    double *b_vv = gdft_take((size_t)(naux * vv) * sizeof(double));
    double *b_ov_t = gdft_take((size_t)(dim * naux) * sizeof(double));
    double *s_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *s_vv = gdft_take_zeros((size_t)vv * sizeof(double));
    double *diag = gdft_take((size_t)dim * sizeof(double));
    if (!b_oo || !b_ov || !b_vv || !b_ov_t || !s_oo || !s_vv || !diag) {
        gdft_arena_free(am);
        return -1;
    }

    if (gdft_mo_facs(bl, naux, n, o, v, nth, facs, co, c_virt, b_oo, b_ov, b_vv) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    /* Transpose b_ov (naux, dim) -> b_ov_t (dim, naux). */
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int64_t ia = 0; ia < dim; ia++) {
        double *dst = b_ov_t + ia * naux;
        for (int64_t p = 0; p < naux; p++)
            dst[p] = b_ov[p * dim + ia];
    }

    _adc2_ctx ctx;
    if (_adc2_alloc_ctx(&ctx, bl, naux, o, v, cfg->triplet ? 1 : 0, nth, par_thr, max_nvec,
            eo, eps_virt, b_oo, b_ov, b_vv, b_ov_t, s_oo, s_vv) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    status = _adc2_build_self_energy(&ctx, s_oo, s_vv, diag);
    if (status != 0) {
        gdft_arena_free(am);
        return status;
    }

    double *evals = gdft_take((size_t)nblk * sizeof(double));
    double *evecs = gdft_take((size_t)(nblk * dim) * sizeof(double));
    double *init_g = gdft_take_zeros((size_t)(nblk * dim) * sizeof(double));
    int8_t *used = gdft_take_zeros((size_t)dim);
    double *cur_evals = gdft_take((size_t)nblk * sizeof(double));
    double *cur_evecs = gdft_take((size_t)(nblk * dim) * sizeof(double));
    double *final_vecs = gdft_take((size_t)(nstates * dim) * sizeof(double));
    double *final_r2 = gdft_take_zeros((size_t)nstates * sizeof(double));
    if (!evals || !evecs || !init_g || !used || !cur_evals || !cur_evecs || !final_vecs || !final_r2) {
        gdft_arena_free(am);
        return -1;
    }

    int64_t maxsub = nblk * 12;
    if (maxsub > dim)
        maxsub = dim;
    if (maxsub < nblk)
        maxsub = nblk;

    int all_conv = 1;
    status = _adc2_cis_init(&ctx, diag, nblk, maxsub, maxit, init_g, used, evals, evecs);
    if (status == 0)
        status = _adc2_block_dav(&ctx, diag, nstates, nblk, maxsub, maxit, conv_tol, init_g, evals, evecs);
    if (status == 0)
        status = _adc2_newton_roots(&ctx, diag, nstates, nblk, maxit, max_macro, conv_tol,
            evals, evecs, init_g, cur_evals, cur_evecs, exc_out, final_vecs, final_r2, &all_conv);
    if (status != 0) {
        gdft_arena_free(am);
        return status;
    }

    if (amps_out)
        memcpy(amps_out, final_vecs, (size_t)(nstates * dim) * sizeof(double));
    if (r2_norm_out)
        memcpy(r2_norm_out, final_r2, (size_t)nstates * sizeof(double));
    if (conv_out)
        *conv_out = all_conv;

    _adc2_trans_props(bl, n, o, v, nstates, nth, ctx.triplet, co, c_virt, dip_ao,
        exc_out, final_vecs, final_r2, osc_out, tdip_out);

    gdft_arena_free(am);
    return 0;
}
