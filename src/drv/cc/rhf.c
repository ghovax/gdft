#include "priv.h"
#include "../../../include/gdft/gdft_trc.h"
#ifdef _OPENMP
#include <omp.h>
#endif

/* Pure BLAS-3 RHF CCSD / MP3 / MP4 / CISD / QCISD + BLAS-3 OpenMP (T) triples.
 * Supports both DF 3-center (b_oo, b_ov, b_vv) and exact 4-center (ex_*) integrals
 * through a single unified, branch-minimal BLAS-3 contraction pipeline. */
int cc_rhf_solve(const gdft_blas *bl, int nth, int64_t o, int64_t v, int64_t nfit,
    const double *b_oo, const double *b_ov, const double *b_vv,
    const double *ex_oooo, const double *ex_ooov, const double *ex_ovov,
    const double *ex_oovv, const double *ex_vvov, const double *ex_vvvv,
    const double *eps_o, const double *eps_v, int kind, int maxit, double tol,
    double *e_corr, double **out_t1, double **out_t2) {
    GDFT_SPAN_FN("cc");
    const int use_exact = (ex_oooo != NULL);
    const int triples = (kind == 1 || kind == 3 || kind == 7);
    const int cisd = (kind == 2);
    const int qcisd = (kind == 3 || kind == 4);
    const int mp_mode = (kind == 5 || kind == 6 || kind == 7);
    const int64_t o2 = o * o, v2 = v * v, ov = o * v, o2v2 = o2 * v2;
    const int64_t op = o * (o + 1) / 2, om = o * (o - 1) / 2;
    const int64_t vp = v * (v + 1) / 2, vm = v * (v - 1) / 2;
    const int64_t namp = ov + o2v2;
    const gdft_mark am = gdft_arena_mark();

    /* MO integral blocks (chemist's notation) */
    double *e_oooo = use_exact ? (double *)ex_oooo : gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *e_ooov = use_exact ? (double *)ex_ooov : gdft_take((size_t)(o2 * ov) * sizeof(double));
    double *e_ovov = use_exact ? (double *)ex_ovov : gdft_take((size_t)(ov * ov) * sizeof(double));
    double *e_oovv_c = use_exact ? (double *)ex_oovv : gdft_take((size_t)(o2 * v2) * sizeof(double));
    double *e_vvov = use_exact ? (double *)ex_vvov : gdft_big_alloc((size_t)(v2 * ov) * sizeof(double));
    double *b_vv_a = (!use_exact && b_vv) ? gdft_big_alloc((size_t)(v * nfit * v) * sizeof(double)) : NULL;

    /* Pre-transposed / spin-adapted integral views for pure BLAS-3 contractions */
    double *l_ovov = gdft_take((size_t)(ov * ov) * sizeof(double));       /* 2*(ia|jb) - (ib|ja) */
    double *e_ovov_k = gdft_take((size_t)(ov * ov) * sizeof(double));     /* (ib|ja) */
    double *e_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));    /* [k,l,c,d] = (kc|ld) */
    double *l_oovv_cd = gdft_take((size_t)(o2 * v2) * sizeof(double));    /* [k,l,c,d] = 2*(kc|ld)-(kd|lc) */
    double *l_ooov = gdft_take((size_t)(o2 * ov) * sizeof(double));       /* [k,i,l,c] = 2*(ki|lc)-(li|kc) */
    double *l_vvov = gdft_big_alloc((size_t)(v2 * ov) * sizeof(double));  /* [a,c,k,d] = 2*(ac|kd)-(ad|kc) */
    double *e_vvvo_t = gdft_big_alloc((size_t)(v2 * ov) * sizeof(double));/* [c,d,a,k] = (ac|kd) */
    double *e_vovv_am = gdft_big_alloc((size_t)(v * o * v2) * sizeof(double)); /* [a,k,c,d] = (ac|kd) */
    double *e_ooov_mi = gdft_take((size_t)(o * o2 * v) * sizeof(double)); /* [i,k,l,c] = (ki|lc) */
    double *e_ooov_lc = gdft_take((size_t)(o2 * ov) * sizeof(double));    /* [l,k,i,c] = (li|kc) */
    double *e_ooov_ki = gdft_take((size_t)(o2 * ov) * sizeof(double));    /* [l,k,i,c] = (ki|lc) */
    double *e_vvov_ac = gdft_big_alloc((size_t)(v * ov * v) * sizeof(double)); /* [a,k,c,d] = (ad|kc) */
    double *m_r1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *ev_ia_ck = gdft_take((size_t)(ov * ov) * sizeof(double));

    /* Amplitudes, residuals, and intermediates */
    double *t1 = gdft_take((size_t)ov * sizeof(double));
    double *t2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *r1 = gdft_take((size_t)ov * sizeof(double));
    double *r2 = gdft_take((size_t)o2v2 * sizeof(double));
    double *tau = gdft_take((size_t)o2v2 * sizeof(double));
    double *ltau = gdft_take((size_t)o2v2 * sizeof(double));
    double *fov = gdft_take((size_t)ov * sizeof(double));
    double *foo = gdft_take((size_t)o2 * sizeof(double));
    double *fvv = gdft_take((size_t)v2 * sizeof(double));
    double *woo = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *w1 = gdft_take((size_t)(ov * ov) * sizeof(double));  /* Wovvo[i,a,k,c] */
    double *w2 = gdft_take((size_t)(ov * ov) * sizeof(double));  /* Wovov[i,a,k,c] */
    double *a1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *a2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *a3 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *s1 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *s2 = gdft_take((size_t)(ov * ov) * sizeof(double));
    double *tmp_o4 = gdft_take((size_t)(o2 * o2) * sizeof(double));
    double *tmp_ov = gdft_take((size_t)(o2v2 > ov * ov ? o2v2 : ov * ov) * sizeof(double));
    double *tmp_x = gdft_take((size_t)namp * sizeof(double));
    double *tau_p = gdft_take((size_t)(op * vp) * sizeof(double));
    double *tau_m = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;

    double *vp_ex = NULL, *vm_ex = NULL;
    if (use_exact) {
        vp_ex = gdft_big_alloc((size_t)(vp * vp) * sizeof(double));
        if (vm > 0) vm_ex = gdft_big_alloc((size_t)(vm * vm) * sizeof(double));
    }

    double *d_x[CC_DIIS], *d_e[CC_DIIS];
    int diis_ok = 1;
    for (int i = 0; i < CC_DIIS; i++) {
        d_x[i] = gdft_take((size_t)namp * sizeof(double));
        d_e[i] = gdft_take((size_t)namp * sizeof(double));
        if (!d_x[i] || !d_e[i]) diis_ok = 0;
    }

    if (!e_oooo || !e_ooov || !e_ovov || !e_oovv_c || !e_vvov || (!use_exact && !b_vv_a)
        || !l_ovov || !e_ovov_k || !e_oovv_cd || !l_oovv_cd || !l_ooov || !l_vvov
        || !e_vvvo_t || !e_vovv_am || !e_ooov_mi || !e_ooov_lc || !e_ooov_ki || !e_vvov_ac || !m_r1 || !ev_ia_ck
        || !t1 || !t2 || !r1 || !r2 || !tau || !ltau || !fov || !foo || !fvv
        || !woo || !w1 || !w2 || !a1 || !a2 || !a3 || !s1 || !s2 || !tmp_o4
        || !tmp_ov || !tmp_x || !tau_p || (om > 0 && vm > 0 && !tau_m)
        || (use_exact && (!vp_ex || (vm > 0 && !vm_ex))) || !diis_ok) {
        gdft_big_free(b_vv_a); gdft_big_free(l_vvov); gdft_big_free(e_vvvo_t);
        gdft_big_free(e_vovv_am); gdft_big_free(e_vvov_ac);
        gdft_big_free(vp_ex); gdft_big_free(vm_ex);
        if (!use_exact) gdft_big_free(e_vvov);
        gdft_arena_free(am);
        return -1;
    }

    /* Build 4-index blocks from 3-index DF tensors if DF mode */
    if (!use_exact) {
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nfit >= 16)
        for (int64_t p = 0; p < nfit; p++) {
            const double *src = b_vv + p * v2;
            for (int64_t a = 0; a < v; a++)
                memcpy(b_vv_a + (a * nfit + p) * v, src + a * v, (size_t)v * sizeof(double));
        }
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, o2, nfit, 1.0, b_oo, o2, b_oo, o2, 0.0, e_oooo, o2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, ov, nfit, 1.0, b_oo, o2, b_ov, ov, 0.0, e_ooov, ov);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, ov, nfit, 1.0, b_ov, ov, b_ov, ov, 0.0, e_ovov, ov);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, nfit, 1.0, b_oo, o2, b_vv, v2, 0.0, e_oovv_c, v2);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v2, ov, nfit, 1.0, b_vv, v2, b_ov, ov, 0.0, e_vvov, ov);
    } else {
        /* Pre-pack exact ex_vvvv[a,b,c,d] = (ac|bd) into symmetric V+ and antisymmetric V- */
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && v >= 8)
        for (int64_t a = 0; a < v; a++) {
            for (int64_t b = a; b < v; b++) {
                const int64_t ab_p = a * v - a * (a - 1) / 2 + (b - a);
                const double *vab = ex_vvvv + (a * v + b) * v2;
                double *dp = vp_ex + ab_p * vp;
                int64_t cd_p = 0;
                for (int64_t c = 0; c < v; c++)
                    for (int64_t d = c; d < v; d++)
                        dp[cd_p++] = vab[c * v + d] + vab[d * v + c];
                if (b > a) {
                    const int64_t ab_m = a * (v - 1) - a * (a - 1) / 2 + (b - a - 1);
                    double *dm = vm_ex + ab_m * vm;
                    int64_t cd_m = 0;
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = c + 1; d < v; d++)
                            dm[cd_m++] = vab[c * v + d] - vab[d * v + c];
                }
            }
        }
    }

#define OOOO(i, j, k, l) e_oooo[((i) * o + (j)) * o2 + (k) * o + (l)]
#define OOOV(i, j, k, a) e_ooov[((i) * o + (j)) * ov + (k) * v + (a)]
#define OVOV(i, a, j, b) e_ovov[((i) * v + (a)) * ov + (j) * v + (b)]
#define OOVV_C(i, j, a, b) e_oovv_c[((i) * o + (j)) * v2 + (a) * v + (b)]
#define VVOV(a, b, k, c) e_vvov[((a) * v + (b)) * ov + (k) * v + (c)]

    /* Precompute spin-adapted and transposed integral views once */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
    for (int64_t i = 0; i < o; i++) {
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    const int64_t jb = j * v + b;
                    const double g1 = OVOV(i, a, j, b), g2 = OVOV(i, b, j, a);
                    l_ovov[ia * ov + jb] = 2.0 * g1 - g2;
                    e_ovov_k[ia * ov + jb] = g2;
                    m_r1[ia * ov + jb] = 2.0 * g1 - OOVV_C(i, j, a, b);
                    ev_ia_ck[(ia * o + j) * v + b] = OVOV(j, b, i, a);
                }
        }
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
    for (int64_t k = 0; k < o; k++) {
        for (int64_t l = 0; l < o; l++) {
            const int64_t kl = k * o + l;
            for (int64_t c = 0; c < v; c++)
                for (int64_t d = 0; d < v; d++) {
                    const double g1 = OVOV(k, c, l, d), g2 = OVOV(k, d, l, c);
                    e_oovv_cd[kl * v2 + c * v + d] = g1;
                    l_oovv_cd[kl * v2 + c * v + d] = 2.0 * g1 - g2;
                }
            for (int64_t i = 0; i < o; i++)
                for (int64_t c = 0; c < v; c++) {
                    l_ooov[(k * o + i) * ov + l * v + c] = 2.0 * OOOV(k, i, l, c) - OOOV(l, i, k, c);
                    e_ooov_mi[i * o2 * v + (k * o + l) * v + c] = OOOV(k, i, l, c);
                    e_ooov_lc[(l * o + k) * ov + i * v + c] = OOOV(l, i, k, c);
                    e_ooov_ki[(l * o + k) * ov + i * v + c] = OOOV(k, i, l, c);
                }
        }
    }
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && v2 >= 16)
    for (int64_t a = 0; a < v; a++) {
        for (int64_t c = 0; c < v; c++) {
            const int64_t ac = a * v + c;
            for (int64_t k = 0; k < o; k++)
                for (int64_t d = 0; d < v; d++) {
                    const double g1 = VVOV(a, c, k, d), g2 = VVOV(a, d, k, c);
                    l_vvov[ac * ov + k * v + d] = 2.0 * g1 - g2;
                    e_vvvo_t[(c * v + d) * ov + a * o + k] = g1;
                    e_vovv_am[a * o * v2 + (k * v + c) * v + d] = g1;
                    e_vvov_ac[(a * ov + k * v + c) * v + d] = g2;
                }
        }
    }

    /* Initial MP2 guess */
    memset(t1, 0, (size_t)ov * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            const double eij = eps_o[i] + eps_o[j];
            double *tij = t2 + (i * o + j) * v2;
            for (int64_t a = 0; a < v; a++) {
                const double eija = eij - eps_v[a];
                for (int64_t b = 0; b < v; b++)
                    tij[a * v + b] = OVOV(i, a, j, b) / (eija - eps_v[b]);
            }
        }

    int diis_cnt = 0;
    double ec = 0.0, prev_r = 1e9;
    const int n_iter = mp_mode ? (kind == 5 ? 1 : 2) : maxit;
    if (mp_mode) {
        double e2 = 0.0;
        for (int64_t i = 0; i < o2v2; i++) e2 += l_oovv_cd[i] * t2[i];
        ec = e2;
    }

    /* Main pure BLAS-3 CCSD iteration loop */
    for (int it = 0; it < n_iter; it++) {

        /* 1. tau, ltau, and symmetric/antisymmetric packed tau_p, tau_m */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double *t2ij = t2 + (i * o + j) * v2;
                double *tauij = tau + (i * o + j) * v2;
                double *ltauij = ltau + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double tia = cisd ? 0.0 : t1[i * v + a];
                    for (int64_t b = 0; b < v; b++) {
                        const double t_ab = t2ij[a * v + b] + tia * t1[j * v + b];
                        const double t_ba = t2ij[b * v + a] + (cisd ? 0.0 : t1[i * v + b] * t1[j * v + a]);
                        tauij[a * v + b] = t_ab;
                        ltauij[a * v + b] = 2.0 * t_ab - t_ba;
                    }
                }
            }

        /* Pack tau_p (op, vp) and tau_m (om, vm) */
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && o >= 4)
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = i; j < o; j++) {
                const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
                const double *tij = tau + (i * o + j) * v2;
                double *dp = tau_p + ij_p * vp;
                int64_t cd_p = 0;
                for (int64_t c = 0; c < v; c++) {
                    dp[cd_p++] = 0.5 * tij[c * v + c];
                    for (int64_t d = c + 1; d < v; d++)
                        dp[cd_p++] = 0.5 * (tij[c * v + d] + tij[d * v + c]);
                }
                if (j > i && vm > 0) {
                    const int64_t ij_m = i * (o - 1) - i * (i - 1) / 2 + (j - i - 1);
                    double *dm = tau_m + ij_m * vm;
                    int64_t cd_m = 0;
                    for (int64_t c = 0; c < v; c++)
                        for (int64_t d = c + 1; d < v; d++)
                            dm[cd_m++] = 0.5 * (tij[c * v + d] - tij[d * v + c]);
                }
            }
        }

        /* 2. Fov[k, c] = sum_{l,d} L_ovov[kc, ld] * t1[ld] */
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, l_ovov, ov, t1, 1, 0.0, fov, 1);

        /* 3. Foo[k, i] = sum_{l,c,d} L_oovv_cd[k,l,c,d] * tau[i,l,c,d] + sum_{l,c} L_ooov[k,i,l,c] * t1[l,c] */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, o * v2, 1.0, l_oovv_cd, o * v2, tau, o * v2, 0.0, foo, o);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, 1, ov, 1.0, l_ooov, ov, t1, 1, 1.0, foo, 1);

        /* 4. Fvv[a, c] = -sum_{k,l,d} tau[k,l,a,d] * L_oovv_cd[k,l,c,d] + sum_{k,d} L_vvov[a,c,k,d] * t1[k,d] */
        {
            const gdft_mark fm = gdft_arena_mark();
            double *ta_a = gdft_take((size_t)(v * o2 * v) * sizeof(double));
            double *lo_c = gdft_take((size_t)(v * o2 * v) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
            for (int64_t kl = 0; kl < o2; kl++)
                for (int64_t a = 0; a < v; a++) {
                    memcpy(ta_a + (a * o2 + kl) * v, tau + (kl * v + a) * v, (size_t)v * sizeof(double));
                    memcpy(lo_c + (a * o2 + kl) * v, l_oovv_cd + (kl * v + a) * v, (size_t)v * sizeof(double));
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, v, v, o2 * v, -1.0, ta_a, o2 * v, lo_c, o2 * v, 0.0, fvv, v);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, 1, ov, 1.0, l_vvov, ov, t1, 1, 1.0, fvv, 1);
            gdft_arena_free(fm);
        }

        /* 5. Woooo[k, l, i, j] */
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * o, o, v, 1.0, e_ooov, v, t1, v, 0.0, tmp_o4, o);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
        for (int64_t k = 0; k < o; k++)
            for (int64_t l = 0; l < o; l++) {
                double *wkl = woo + (k * o + l) * o2;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++) {
                        double val = OOOO(k, i, l, j);
                        if (!cisd)
                            val += tmp_o4[((k * o + i) * o + l) * o + j] + tmp_o4[((l * o + j) * o + k) * o + i];
                        wkl[i * o + j] = val;
                    }
            }
        if (!cisd)
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2, o2, v2, 1.0, e_oovv_cd, v2, tau, v2, 1.0, woo, o2);

        /* 6. Wovvo (w1[ia, kc]) and Wovov (w2[ia, kc]) via pure BLAS-3 DGEMM */
        if (!cisd) {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t row = (i * v + a) * ov;
                    for (int64_t l = 0; l < o; l++) {
                        const double *t2il = t2 + (i * o + l) * v2;
                        const double *t2li = t2 + (l * o + i) * v2;
                        for (int64_t d = 0; d < v; d++) {
                            const double tid = t1[i * v + d], tla = t1[l * v + a];
                            const double t_ilad = t2il[a * v + d], t_ilda = t2il[d * v + a];
                            const double t_liad = t2li[a * v + d];
                            a1[row + l * v + d] = t_ilad - 0.5 * t_ilda;
                            a2[row + l * v + d] = t_ilad + 2.0 * tid * tla;
                            a3[row + l * v + d] = 0.5 * t_liad + tid * tla;
                        }
                    }
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, e_ovov, ov, 0.0, s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -0.5, a2, ov, e_ovov_k, ov, 1.0, s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, a3, ov, e_ovov_k, ov, 0.0, s2, ov);

            /* t1 * VVOV and t1 * OOOV terms via BLAS-3 DGEMM */
            const gdft_mark wm = gdft_arena_mark();
            double *tv1 = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [i,a,k,c] = sum_d t1[i,d]*(ad|kc) */
            double *tv2 = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [i,a,k,c] = sum_d t1[i,d]*(ac|kd) */
            double *to1 = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [a,k,i,c] = sum_l t1[l,a]*(li|kc) */
            double *to2 = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [a,k,i,c] = sum_l t1[l,a]*(ki|lc) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, e_vvov_ac, v, 0.0, tv1, v * ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v * ov, v, 1.0, t1, v, e_vvov, v, 0.0, tv2, v * ov);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, e_ooov_lc, o * ov, 0.0, to1, o * ov);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, e_ooov_ki, o * ov, 0.0, to2, o * ov);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const int64_t kc = k * v + c;
                            const double val1 = OVOV(k, c, i, a) + tv1[(i * v + a) * ov + kc]
                                - to1[(a * o + k) * ov + i * v + c] + s1[ia * ov + kc];
                            const double val2 = OOVV_C(k, i, a, c) + tv2[(i * v2 + a * v + c) * o + k]
                                - to2[(a * o + k) * ov + i * v + c] + s2[ia * ov + kc];
                            w1[ia * ov + kc] = val1;
                            w2[ia * ov + kc] = val2;
                        }
                }
            gdft_arena_free(wm);
        } else {
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            w1[ia * ov + k * v + c] = OVOV(k, c, i, a);
                            w2[ia * ov + k * v + c] = OOVV_C(k, i, a, c);
                        }
                }
        }

        /* 7. Singles residual R1[i, a] via 100% BLAS-3 DGEMM */
        memset(r1, 0, (size_t)ov * sizeof(double));
        if (!cisd) {
            /* + sum_c fvv[a, c] * t1[i, c] - sum_k foo[k, i] * t1[k, a] */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, v, 1.0, t1, v, fvv, v, 1.0, r1, v);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, o, -1.0, foo, o, t1, v, 1.0, r1, v);
            /* + sum_{k,c} (2*t2[k,i,c,a] - t2[k,i,a,c] + t1[i,c]*t1[k,a]) * fov[k,c] */
            {
                const gdft_mark r1m = gdft_arena_mark();
                double *t_iakc = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t a = 0; a < v; a++) {
                        double *dst = t_iakc + (i * v + a) * ov;
                        for (int64_t k = 0; k < o; k++) {
                            const double *t2ki = t2 + (k * o + i) * v2;
                            const double tka = t1[k * v + a];
                            for (int64_t c = 0; c < v; c++)
                                dst[k * v + c] = 2.0 * t2ki[c * v + a] - t2ki[a * v + c] + t1[i * v + c] * tka;
                        }
                    }
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, t_iakc, ov, fov, 1, 1.0, r1, 1);
                gdft_arena_free(r1m);
            }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, 1, ov, 1.0, m_r1, ov, t1, 1, 1.0, r1, 1);
        /* + sum_{k,c,d} (2*tau[i,k,c,d] - tau[i,k,d,c]) * (ac|kd) */
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, o * v2, 1.0, ltau, o * v2, e_vovv_am, o * v2, 1.0, r1, v);
        /* - sum_{k,l,c} (2*tau[k,l,a,c] - tau[k,l,c,a]) * (ki|lc) */
        {
            const gdft_mark r1m = gdft_arena_mark();
            double *lt_a = gdft_take((size_t)(v * o2 * v) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
            for (int64_t kl = 0; kl < o2; kl++)
                for (int64_t a = 0; a < v; a++)
                    memcpy(lt_a + (a * o2 + kl) * v, ltau + (kl * v + a) * v, (size_t)v * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, v, o2 * v, -1.0, e_ooov_mi, o2 * v, lt_a, o2 * v, 1.0, r1, v);
            gdft_arena_free(r1m);
        }

        /* 8. Doubles residual R2[i, j, a, b] via 100% BLAS-3 DGEMM */
        /* 8a. Hole-hole ladder: Woooo^T * tau */
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o2, v2, o2, 1.0, woo, o2, tau, v2, 0.0, r2, v2);

        /* 8b. Particle-particle ladder: 4x faster symmetric/antisymmetric (+/-) BLAS-3 DGEMM */
        {
            const gdft_mark pm = gdft_arena_mark();
            double *rp = gdft_take((size_t)(op * vp) * sizeof(double));
            double *rm = (om > 0 && vm > 0) ? gdft_take((size_t)(om * vm) * sizeof(double)) : NULL;
            if (use_exact) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, op, vp, vp, 1.0, tau_p, vp, vp_ex, vp, 0.0, rp, vp);
                if (om > 0 && vm > 0)
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, om, vm, vm, 1.0, tau_m, vm, vm_ex, vm, 0.0, rm, vm);
            } else {
                /* AMX/BLAS-3 peak DF +/- particle-particle ladder:
                 * ONE giant DGEMM per 'a' computes all (ac|bd) for b in [a, v) with zero OMP/BLAS contention,
                 * followed by parallel +/- packing and TWO giant DGEMMs against tau_p / tau_m. */
                const gdft_mark tm = gdft_arena_mark();
                double *va_buf = gdft_take((size_t)(v * v2) * sizeof(double));
                double *vp_row = gdft_take((size_t)(v * vp) * sizeof(double));
                double *vm_row = vm > 0 ? gdft_take((size_t)(v * vm) * sizeof(double)) : NULL;
                double *rp_col = gdft_take((size_t)(op * v) * sizeof(double));
                double *rm_col = (om > 0 && vm > 0) ? gdft_take((size_t)(om * v) * sizeof(double)) : NULL;
                for (int64_t a = 0; a < v; a++) {
                    const int64_t nb = v - a;
                    const double *ba = b_vv_a + a * nfit * v;
                    /* va_buf[c, bi*v + d] = (ac | (a+bi) d) in ONE giant BLAS-3 DGEMM */
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, nb * v, nfit, 1.0, ba, v, b_vv + a * v, v2, 0.0, va_buf, nb * v);
                    const int64_t ldv = nb * v;
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && nb >= 4)
                    for (int64_t bi = 0; bi < nb; bi++) {
                        double *dp = vp_row + bi * vp;
                        const int64_t boff = bi * v;
                        int64_t cd_p = 0;
                        for (int64_t c = 0; c < v; c++) {
                            const double *rc = va_buf + c * ldv + boff;
                            for (int64_t d = c; d < v; d++)
                                dp[cd_p++] = rc[d] + va_buf[d * ldv + boff + c];
                        }
                        if (bi > 0 && vm > 0) {
                            double *dm = vm_row + (bi - 1) * vm;
                            int64_t cd_m = 0;
                            for (int64_t c = 0; c < v; c++) {
                                const double *rc = va_buf + c * ldv + boff;
                                for (int64_t d = c + 1; d < v; d++)
                                    dm[cd_m++] = rc[d] - va_buf[d * ldv + boff + c];
                            }
                        }
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, op, nb, vp, 1.0, tau_p, vp, vp_row, vp, 0.0, rp_col, nb);
                    const int64_t ab0_p = a * v - a * (a - 1) / 2;
                    for (int64_t ij_p = 0; ij_p < op; ij_p++)
                        memcpy(rp + ij_p * vp + ab0_p, rp_col + ij_p * nb, (size_t)nb * sizeof(double));
                    if (om > 0 && vm > 0 && nb > 1) {
                        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, om, nb - 1, vm, 1.0, tau_m, vm, vm_row, vm, 0.0, rm_col, nb - 1);
                        const int64_t ab0_m = a * (v - 1) - a * (a - 1) / 2;
                        for (int64_t ij_m = 0; ij_m < om; ij_m++)
                            memcpy(rm + ij_m * vm + ab0_m, rm_col + ij_m * (nb - 1), (size_t)(nb - 1) * sizeof(double));
                    }
                }
                gdft_arena_free(tm);
            }

            /* Unpack rp (op, vp) and rm (om, vm) into r2 (o, o, v, v) */
#pragma omp parallel for num_threads(nth) schedule(dynamic, 1) if (nth > 1 && o >= 4)
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = i; j < o; j++) {
                    const int64_t ij_p = i * o - i * (i - 1) / 2 + (j - i);
                    const double *srp = rp + ij_p * vp;
                    const double *srm = (j > i && vm > 0) ? (rm + (i * (o - 1) - i * (i - 1) / 2 + (j - i - 1)) * vm) : NULL;
                    double *rij = r2 + (i * o + j) * v2;
                    double *rji = r2 + (j * o + i) * v2;
                    int64_t ab_p = 0, ab_m = 0;
                    for (int64_t a = 0; a < v; a++) {
                        const double sp_d = srp[ab_p++];
                        rij[a * v + a] += sp_d;
                        if (j > i) rji[a * v + a] += sp_d;
                        for (int64_t b = a + 1; b < v; b++) {
                            const double sp = srp[ab_p++];
                            const double sm = srm ? srm[ab_m++] : 0.0;
                            rij[a * v + b] += sp + sm;
                            rij[b * v + a] += sp - sm;
                            if (j > i) {
                                rji[a * v + b] += sp - sm;
                                rji[b * v + a] += sp + sm;
                            }
                        }
                    }
                }
            }
            gdft_arena_free(pm);
        }

        /* 8c. -P(ia,jb) sum_{c,d,k} tau[i,j,c,d] * (ac|kd) * t1[k,b] */
        if (!cisd) {
            const gdft_mark cm = gdft_arena_mark();
            double *x_ijak = gdft_take((size_t)(o2 * ov) * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2, ov, v2, 1.0, tau, v2, e_vvvo_t, ov, 0.0, x_ijak, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, x_ijak, o, t1, v, 0.0, tmp_ov, v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            r2[((i * o + j) * v + a) * v + b] -= tmp_ov[((i * o + j) * v + a) * v + b]
                                + tmp_ov[((j * o + i) * v + b) * v + a];
            gdft_arena_free(cm);
        }

        /* 8d. Particle-hole ring contractions: W1 (Wovvo) & W2 (Wovov) with t2 via 3 DGEMMs */
        {
            const gdft_mark wm = gdft_arena_mark();
            double *t_kcjb = gdft_take((size_t)(ov * ov) * sizeof(double));
            double *t_kcbj = gdft_take((size_t)(ov * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && ov >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    for (int64_t k = 0; k < o; k++)
                        for (int64_t c = 0; c < v; c++) {
                            const int64_t kc = k * v + c;
                            const double val1 = w1[ia * ov + kc], val2 = w2[ia * ov + kc];
                            a1[ia * ov + kc] = 2.0 * val1 - val2;
                            a2[ia * ov + kc] = val1;
                            a3[ia * ov + kc] = val2;
                            t_kcjb[kc * ov + ia] = t2[((k * o + i) * v + c) * v + a];
                            t_kcbj[kc * ov + ia] = t2[((k * o + i) * v + a) * v + c];
                        }
                }
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, 1.0, a1, ov, t_kcjb, ov, 0.0, s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, a2, ov, t_kcbj, ov, 1.0, s1, ov);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, ov, ov, ov, -1.0, a3, ov, t_kcbj, ov, 0.0, s2, ov);
            gdft_arena_free(wm);
        }

        /* 8e. Dressed Fvv/Foo contractions with t2 + singles-dressed (ac|jb) - (ki|jb) via BLAS-3 DGEMM */
        {
            const gdft_mark fm = gdft_arena_mark();
            double *fvv_p = gdft_take((size_t)v2 * sizeof(double));
            double *foo_p = gdft_take((size_t)o2 * sizeof(double));
            memcpy(fvv_p, fvv, (size_t)v2 * sizeof(double));
            memcpy(foo_p, foo, (size_t)o2 * sizeof(double));
            if (!cisd) {
                /* fvv_p[a, c] -= sum_k t1[k, a] * fov[k, c]; foo_p[k, i] += sum_c t1[i, c] * fov[k, c] */
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, o, -1.0, t1, v, fov, v, 1.0, fvv_p, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o, o, v, 1.0, fov, v, t1, v, 1.0, foo_p, o);
            }
            /* tmp_ov = t2 * fvv_p^T  (o2*v, v, v) */
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, v, v, 1.0, t2, v, fvv_p, v, 0.0, tmp_ov, v);
            /* Add foo_p^T * t2 into tmp_ov: pack t2_ki[k, i, a, b] -> dgemm -> subtract */
            double *tmp_f2 = gdft_take((size_t)o2v2 * sizeof(double));
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o * v2, o, 1.0, foo_p, o, t2, o * v2, 0.0, tmp_f2, o * v2);
            /* t1 * VVOV - t1 * OOOV - t1 * OVOV * t1 terms via BLAS-3 DGEMM */
            double *g_vv = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [j,a,i,b] = sum_c t1[j,c]*(ac|ib) */
            double *g_oo = gdft_take((size_t)(o * v * ov) * sizeof(double)); /* [a,j,i,b] = sum_k t1[k,a]*(kj|ib) */
            double *g_ov = gdft_take((size_t)(o * ov * o) * sizeof(double)); /* [j,i,a,k] = sum_c t1[j,c]*(kc|ia) */
            double *g_ov2 = gdft_take((size_t)o2v2 * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v * ov, v, 1.0, t1, v, e_vvov, v * ov, 0.0, g_vv, v * ov);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o * ov, o, 1.0, t1, v, e_ooov, o * ov, 0.0, g_oo, o * ov);
            if (!cisd) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, ov * o, o, v, 1.0, ev_ia_ck, v, t1, v, 0.0, g_ov, o);
                /* Now g_ov[((i*v+a)*o + k)*o + j] = akij(i,a,j,k). Contract with t1[k,b]: */
                double *akij_ija_k = gdft_take((size_t)(o2 * ov) * sizeof(double));
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t k = 0; k < o; k++)
                                akij_ija_k[((i * o + j) * v + a) * o + k] = g_ov[((i * v + a) * o + k) * o + j];
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o2 * v, v, o, 1.0, akij_ija_k, o, t1, v, 0.0, g_ov2, v);
                /* Also include + sum_{k,c} OOVV_C(k, i, b, c) * t1[k, a] * t1[j, c] (subtracted in R2 assembly) */
                double *oovv_kibj = gdft_take((size_t)(o2 * ov) * sizeof(double));
                double *oovv_aijb = gdft_take((size_t)o2v2 * sizeof(double));
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, o2 * v, o, v, 1.0, e_oovv_c, v, t1, v, 0.0, oovv_kibj, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o2 * v, o, 1.0, t1, v, oovv_kibj, o2 * v, 0.0, oovv_aijb, o2 * v);
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        for (int64_t a = 0; a < v; a++)
                            for (int64_t b = 0; b < v; b++)
                                g_ov2[((i * o + j) * v + a) * v + b] += oovv_aijb[a * o2 * v + (i * v + b) * o + j];
            } else {
                memset(g_ov2, 0, (size_t)o2v2 * sizeof(double));
            }

            /* Assemble final R2[i, j, a, b] */
#pragma omp parallel for collapse(2) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++) {
                    double *rij = r2 + (i * o + j) * v2;
                    for (int64_t a = 0; a < v; a++) {
                        const int64_t ia = i * v + a, ja = j * v + a;
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t jb = j * v + b, ib = i * v + b;
                            double r = rij[a * v + b] + OVOV(i, a, j, b)
                                + s1[ia * ov + jb] + s1[jb * ov + ia]
                                + s2[ib * ov + ja] + s2[ja * ov + ib]
                                + tmp_ov[((i * o + j) * v + a) * v + b] + tmp_ov[((j * o + i) * v + b) * v + a]
                                - tmp_f2[((i * o + j) * v + a) * v + b] - tmp_f2[((j * o + i) * v + b) * v + a]
                                + g_vv[(j * v + b) * ov + ia] + g_vv[(i * v + a) * ov + jb]
                                - g_oo[(b * o + j) * ov + ia] - g_oo[(a * o + i) * ov + jb]
                                - g_ov2[((i * o + j) * v + a) * v + b] - g_ov2[((j * o + i) * v + b) * v + a];
                            rij[a * v + b] = r;
                        }
                    }
                }
            gdft_arena_free(fm);
        }

        /* 9. Update amplitudes, record DIIS error vector (t_new - t_old), and extrapolate */
        double rmax = 0.0;
        for (int64_t i = 0; i < o; i++)
            for (int64_t a = 0; a < v; a++) {
                const int64_t ia = i * v + a;
                const double t1n = r1[ia] / (eps_o[i] - eps_v[a]);
                const double dt = t1n - t1[ia];
                if (fabs(dt) > rmax) rmax = fabs(dt);
                tmp_x[ia] = dt;
                t1[ia] = t1n;
            }
#pragma omp parallel for collapse(2) reduction(max : rmax) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double eij = eps_o[i] + eps_o[j];
                const int64_t ij_off = (i * o + j) * v2;
                double *t2ij = t2 + ij_off;
                const double *r2ij = r2 + ij_off;
                double *dtij = tmp_x + ov + ij_off;
                for (int64_t a = 0; a < v; a++) {
                    const double eija = eij - eps_v[a];
                    for (int64_t b = 0; b < v; b++) {
                        const double t2n = r2ij[a * v + b] / (eija - eps_v[b]);
                        const double dt = t2n - t2ij[a * v + b];
                        if (fabs(dt) > rmax) rmax = fabs(dt);
                        dtij[a * v + b] = dt;
                        t2ij[a * v + b] = t2n;
                    }
                }
            }

        if (mp_mode) {
            if (kind == 5) {
                double e3 = 0.0;
                for (int64_t i = 0; i < o2v2; i++) e3 += l_oovv_cd[i] * t2[i];
                ec = e3;
                break;
            }
        }

        if (!mp_mode) {
            if (rmax > 5.0 * prev_r && it > 2) diis_cnt = 0;
            prev_r = rmax;
            int slot;
            if (diis_cnt < CC_DIIS) {
                slot = diis_cnt++;
            } else {
                double *tx = d_x[0], *te = d_e[0];
                for (int k = 0; k < CC_DIIS - 1; k++) { d_x[k] = d_x[k + 1]; d_e[k] = d_e[k + 1]; }
                d_x[CC_DIIS - 1] = tx; d_e[CC_DIIS - 1] = te;
                slot = CC_DIIS - 1;
            }
            memcpy(d_x[slot], t1, (size_t)ov * sizeof(double));
            memcpy(d_x[slot] + ov, t2, (size_t)o2v2 * sizeof(double));
            memcpy(d_e[slot], tmp_x, (size_t)namp * sizeof(double));
            if (diis_cnt >= 2) {
                cc_diis(diis_cnt, namp, d_x, d_e, tmp_x);
                memcpy(t1, tmp_x, (size_t)ov * sizeof(double));
                memcpy(t2, tmp_x + ov, (size_t)o2v2 * sizeof(double));
            }
        }

        /* Compute correlation energy */
        double e_new = 0.0;
#pragma omp parallel for collapse(2) reduction(+ : e_new) num_threads(nth) schedule(static) if (nth > 1 && o2 >= 16)
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++) {
                const double *t2ij = t2 + (i * o + j) * v2;
                const double *lij = l_oovv_cd + (i * o + j) * v2;
                for (int64_t a = 0; a < v; a++) {
                    const double tia = cisd ? 0.0 : t1[i * v + a];
                    for (int64_t b = 0; b < v; b++)
                        e_new += lij[a * v + b] * (t2ij[a * v + b] + tia * t1[j * v + b]);
                }
            }
        ec = e_new;
        if (!mp_mode && rmax < tol)
            break;
    }

    /* 10. Pure BLAS-3 OpenMP (T) perturbative triples (with bl->set_threads(1) inside parallel region!) */
    if (triples && o >= 1 && v >= 1) {
        const int64_t v3 = v2 * v;
        const gdft_mark tm = gdft_arena_mark();
        const int64_t ntrip = o * (o + 1) * (o + 2) / 6;
        int64_t *ti_a = gdft_take((size_t)ntrip * sizeof(int64_t));
        int64_t *tj_a = gdft_take((size_t)ntrip * sizeof(int64_t));
        int64_t *tk_a = gdft_take((size_t)ntrip * sizeof(int64_t));
        double *ek_dbc = gdft_big_alloc((size_t)(o * v3) * sizeof(double));   /* [k, d, b, c] = (bd|kc) */
        double *t2_abm = gdft_take((size_t)(o * v2 * o) * sizeof(double));    /* [i, a, b, m] = t2[i,m,a,b] */
        double *oo_kjm = gdft_take((size_t)(o2 * o * v) * sizeof(double));    /* [k, j, m, c] = (kc|mj) */
        if (ti_a && tj_a && tk_a && ek_dbc && t2_abm && oo_kjm) {
            int64_t idx = 0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = i; j < o; j++)
                    for (int64_t k = j; k < o; k++) {
                        ti_a[idx] = i; tj_a[idx] = j; tk_a[idx] = k; idx++;
                    }
#pragma omp parallel for num_threads(nth) schedule(static) if (nth > 1 && o * v >= 32)
            for (int64_t k = 0; k < o; k++) {
                double *ek = ek_dbc + k * v3;
                for (int64_t d = 0; d < v; d++)
                    for (int64_t b = 0; b < v; b++)
                        for (int64_t c = 0; c < v; c++)
                            ek[(d * v + b) * v + c] = VVOV(b, d, k, c);
                for (int64_t m1 = 0; m1 < o; m1++)
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            t2_abm[(k * v2 + a * v + b) * o + m1] = t2[((k * o + m1) * v + a) * v + b];
                for (int64_t j = 0; j < o; j++)
                    for (int64_t m1 = 0; m1 < o; m1++)
                        for (int64_t c = 0; c < v; c++)
                            oo_kjm[((k * o + j) * o + m1) * v + c] = OOOV(m1, j, k, c);
            }

            double et = 0.0;
            const int saved_bl = bl->get_threads ? bl->get_threads() : 0;
            if (bl->set_threads && nth > 1 && ntrip >= 2) bl->set_threads(1);

#pragma omp parallel num_threads(nth) reduction(+ : et) if (nth > 1 && ntrip >= 2)
            {
                const gdft_mark lm = gdft_arena_mark();
                double *w3 = gdft_take((size_t)v3 * sizeof(double));
                double *p3 = gdft_take((size_t)v3 * sizeof(double));
#pragma omp for schedule(dynamic, 1)
                for (int64_t t = 0; t < ntrip; t++) {
                    const int64_t i = ti_a[t], j = tj_a[t], k = tk_a[t];
                    /* Particle contractions: 6 BLAS-3 DGEMMs (v, v^2, v) */
                    /* (i,j,k) -> w3[a,b,c] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + j) * v2, v, ek_dbc + k * v3, v2, 0.0, w3, v2);
                    /* (i,k,j) -> p3[a,c,b] -> add to w3[a,b,c] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (i * o + k) * v2, v, ek_dbc + j * v3, v2, 0.0, p3, v2);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(a * v + c) * v + b];
                    /* (j,i,k) -> p3[b,a,c] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + i) * v2, v, ek_dbc + k * v3, v2, 0.0, p3, v2);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(b * v + a) * v + c];
                    /* (j,k,i) -> p3[b,c,a] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (j * o + k) * v2, v, ek_dbc + i * v3, v2, 0.0, p3, v2);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(b * v + c) * v + a];
                    /* (k,i,j) -> p3[c,a,b] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + i) * v2, v, ek_dbc + j * v3, v2, 0.0, p3, v2);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(c * v + a) * v + b];
                    /* (k,j,i) -> p3[c,b,a] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v, v2, v, 1.0, t2 + (k * o + j) * v2, v, ek_dbc + i * v3, v2, 0.0, p3, v2);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(c * v + b) * v + a];

                    /* Hole contractions: 6 BLAS-3 DGEMMs (v^2, v, o) instead of scalar 4-nested loop! */
                    /* -sum_m t2[i,m,a,b] * (kc|mj) -> directly into w3[a,b,c] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + i * v2 * o, o, oo_kjm + (k * o + j) * ov, v, 1.0, w3, v);
                    /* -sum_m t2[i,m,a,c] * (jb|mk) -> p3[a,c,b] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + i * v2 * o, o, oo_kjm + (j * o + k) * ov, v, 0.0, p3, v);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(a * v + c) * v + b];
                    /* -sum_m t2[j,m,b,a] * (kc|mi) -> p3[b,a,c] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + j * v2 * o, o, oo_kjm + (k * o + i) * ov, v, 0.0, p3, v);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(b * v + a) * v + c];
                    /* -sum_m t2[j,m,b,c] * (ia|mk) -> p3[b,c,a] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + j * v2 * o, o, oo_kjm + (i * o + k) * ov, v, 0.0, p3, v);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(b * v + c) * v + a];
                    /* -sum_m t2[k,m,c,a] * (jb|mi) -> p3[c,a,b] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + k * v2 * o, o, oo_kjm + (j * o + i) * ov, v, 0.0, p3, v);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(c * v + a) * v + b];
                    /* -sum_m t2[k,m,c,b] * (ia|mj) -> p3[c,b,a] */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, v2, v, o, -1.0, t2_abm + k * v2 * o, o, oo_kjm + (i * o + j) * ov, v, 0.0, p3, v);
                    for (int64_t a = 0; a < v; a++)
                        for (int64_t b = 0; b < v; b++)
                            for (int64_t c = 0; c < v; c++)
                                w3[(a * v + b) * v + c] += p3[(c * v + b) * v + a];

                    /* Fused V3 + (T) energy contraction */
                    const double eijk = eps_o[i] + eps_o[j] + eps_o[k];
                    const double wt = (i == j && j == k) ? (1.0 / 3.0) : ((i == j || j == k) ? 1.0 : 2.0);
                    double loc_e = 0.0;
                    for (int64_t a = 0; a < v; a++) {
                        const double t_ia = t1[i * v + a], eijka = eijk - eps_v[a];
                        for (int64_t b = 0; b < v; b++) {
                            const double t_jb = t1[j * v + b], eijkab = eijka - eps_v[b];
                            const double g_iajb = OVOV(i, a, j, b);
                            for (int64_t c = 0; c < v; c++) {
                                const double w_abc = w3[(a * v + b) * v + c];
                                const double w_acb = w3[(a * v + c) * v + b];
                                const double w_bac = w3[(b * v + a) * v + c];
                                const double w_bca = w3[(b * v + c) * v + a];
                                const double w_cab = w3[(c * v + a) * v + b];
                                const double w_cba = w3[(c * v + b) * v + a];
                                const double v_abc = w_abc + t_ia * OVOV(j, b, k, c)
                                    + t_jb * OVOV(i, a, k, c) + t1[k * v + c] * g_iajb;
                                const double z = (4.0 * w_abc + w_bca + w_cab - 2.0 * (w_acb + w_bac + w_cba));
                                loc_e += z * v_abc / (eijkab - eps_v[c]);
                            }
                        }
                    }
                    et += wt * loc_e;
                }
                gdft_arena_free(lm);
            }
            if (bl->set_threads && nth > 1 && ntrip >= 2) bl->set_threads(saved_bl);
            ec += et;
        }
        gdft_big_free(ek_dbc);
        gdft_arena_free(tm);
    }

    (void)qcisd;
    *e_corr = ec;
    if (out_t1) {
        *out_t1 = malloc((size_t)ov * sizeof(double));
        if (*out_t1) memcpy(*out_t1, t1, (size_t)ov * sizeof(double));
    }
    if (out_t2) {
        *out_t2 = malloc((size_t)o2v2 * sizeof(double));
        if (*out_t2) memcpy(*out_t2, t2, (size_t)o2v2 * sizeof(double));
    }

#undef OOOO
#undef OOOV
#undef OVOV
#undef OOVV_C
#undef VVOV

    gdft_big_free(b_vv_a); gdft_big_free(l_vvov); gdft_big_free(e_vvvo_t);
    gdft_big_free(e_vovv_am); gdft_big_free(e_vvov_ac);
    gdft_big_free(vp_ex); gdft_big_free(vm_ex);
    if (!use_exact) gdft_big_free(e_vvov);
    gdft_arena_free(am);
    return 0;
}
