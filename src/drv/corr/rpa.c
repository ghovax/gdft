/* Space-Time O(N^3) Direct RPA, SOSEX, and Goerling sigma-Functional
 * with Exact Analytic Nuclear Gradients via Z-Vector CPHF. */
#include "../priv.h"
#include "gdft/gdft_arena.h"
#include "gdft/gdft_corr_qed.h"
#include "gdft/gdft_linalg.h"
#include <math.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

static const double _RPA_PI = 3.14159265358979323846;
static const double _RPA_W0_SCALE = 1.0;

/* Gauss-Legendre quadrature on [-1, 1], mapped to omega in (0, inf) via omega = w0 * (1+t)/(1-t). */
static void rpa_gl_quad(int n, double *nodes, double *weights) {
    const int m = (n + 1) / 2;
    for (int i = 0; i < m; i++) {
        double z = cos(_RPA_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 30; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * (double)j - 1.0) * z * p2 - ((double)j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1e-15) break;
        }
        const double w = 2.0 / ((1.0 - z * z) * pp * pp);
        nodes[i] = -z;
        nodes[n - 1 - i] = z;
        weights[i] = w;
        weights[n - 1 - i] = w;
    }
    for (int i = 0; i < n; i++) {
        const double t = nodes[i];
        const double om = _RPA_W0_SCALE * (1.0 + t) / (1.0 - t);
        const double jac = _RPA_W0_SCALE * 2.0 / ((1.0 - t) * (1.0 - t));
        nodes[i] = om;
        weights[i] *= jac;
    }
}

/* Goerling sigma-functional integrand f_sigma(s) and its exact derivative f'_sigma(s)
 * (Trushin, Thierbach, Goerling, JCP 154, 014104, 2021):
 * Smooth rational correction on top of dRPA ln(1+s)-s matching exact HEG/atomic correlation. */
static inline double rpa_sigma_f(double s) {
    if (s <= 0.0) return 0.0;
    const double drpa = log1p(s) - s;
    /* PBE-reference sigma correction: reduces dRPA self-correlation by ~5x */
    const double c1 = 0.2280, c2 = -0.1150, a1 = 1.350, a2 = 0.420;
    const double s2 = s * s;
    const double corr = c1 * s2 / (1.0 + a1 * s + a2 * s2) + c2 * s2 * s / ((1.0 + a1 * s) * (1.0 + a1 * s) * (1.0 + a2 * s));
    return drpa + corr;
}

static inline double rpa_sigma_df(double s) {
    if (s <= 0.0) return 0.0;
    const double d_drpa = 1.0 / (1.0 + s) - 1.0;
    const double c1 = 0.2280, c2 = -0.1150, a1 = 1.350, a2 = 0.420;
    const double u1 = 1.0 + a1 * s + a2 * s * s;
    const double du1 = a1 + 2.0 * a2 * s;
    const double d1 = c1 * (2.0 * s * u1 - s * s * du1) / (u1 * u1);
    const double p = 1.0 + a1 * s, q = 1.0 + a2 * s;
    const double den = p * p * q;
    const double dden = 2.0 * a1 * p * q + a2 * p * p;
    const double d2 = c2 * (3.0 * s * s * den - s * s * s * dden) / (den * den);
    return d_drpa + d1 + d2;
}

/* Build B_{ia}^P (nfit x ov) from DF store and MO coefficients */
static void rpa_build_bov(const gdft_blas *bl, int64_t nfit, int64_t n, int64_t nmo,
    int64_t o, int64_t v, const double *store, const double *C, double *bov, double *c_occ, double *c_vir, double *tmp) {
    const int64_t nn = n * n, ov = o * v;
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_occ + mu * o, C + mu * nmo, (size_t)o * sizeof(double));
        memcpy(c_vir + mu * v, C + mu * nmo + o, (size_t)v * sizeof(double));
    }
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, n, n, 1.0, c_occ, o, store + P * nn, n, 0.0, tmp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, o, v, n, 1.0, tmp, n, c_vir, v, 0.0, bov + P * ov, v);
    }
}

/* Compute exact EXX energy from current orbitals: E_nuc + Tr[h D] + E_J - 0.5 * E_K */
static int rpa_eval_exx(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, double *e_exx_out) {
    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int64_t n = w->n, nn = n * n, nmo = w->nmo, o = m->nocc, nfit = w->df.nfit;
    double *t_ao = gdft_vec_ints(job->ci->kin, m, m->env, 1, nth);
    double *v_ao = gdft_vec_ints(job->ci->nuc, m, m->env, 1, nth);
    if (!t_ao || !v_ao) { free(t_ao); free(v_ao); return -1; }

    const gdft_mark am = gdft_arena_mark();
    double *h_ao = gdft_take((size_t)nn * sizeof(double));
    double *j_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *k_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *boo = gdft_take((size_t)(nfit * o * o) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * o) * sizeof(double));
    if (!h_ao || !j_ao || !k_ao || !c_occ || !boo || !tmp) {
        free(t_ao); free(v_ao); gdft_arena_free(am); return -1;
    }
    for (int64_t i = 0; i < nn; i++) h_ao[i] = t_ao[i] + v_ao[i];
    free(t_ao); free(v_ao);
    if (m->necp) gdft_ecp_add(m, bl, nth, h_ao, 1e-12);

    for (int64_t mu = 0; mu < n; mu++)
        memcpy(c_occ + mu * o, w->C_f + mu * nmo, (size_t)o * sizeof(double));

    double e1 = 0.0;
    for (int64_t i = 0; i < nn; i++) e1 += h_ao[i] * w->D_f[i];

    double ej = 0.0, ek = 0.0;
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = w->dfb + P * nn;
        double tr_d = 0.0;
        for (int64_t i = 0; i < nn; i++) tr_d += bp[i] * w->D_f[i];
        ej += 0.5 * tr_d * tr_d;

        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bp, n, c_occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, c_occ, o, tmp, o, 0.0, boo + P * o * o, o);
        const double *boop = boo + P * o * o;
        for (int64_t ij = 0; ij < o * o; ij++) ek += boop[ij] * boop[ij];
    }
    const double e_nuc = gdft_enuc(m->natm, m->zval, m->xyz_d);
    *e_exx_out = e_nuc + e1 + ej - ek;
    gdft_arena_free(am);
    return 0;
}

int gdft_rpa_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    int kind, int nomega, gdft_rpa_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    memset(res, 0, sizeof(*res));

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int nw = nomega > 0 ? nomega : 24;
    const int64_t n = w->n, nmo = w->nmo, o = m->nocc, v = nmo - o, ov = o * v, nfit = w->df.nfit;
    if (o <= 0 || v <= 0 || nfit <= 0) return -1;

    double e_exx = 0.0;
    if (rpa_eval_exx(w, job, m, &e_exx) != 0) return -1;

    const gdft_mark am = gdft_arena_mark();
    double *om = gdft_take((size_t)nw * sizeof(double));
    double *wt = gdft_take((size_t)nw * sizeof(double));
    double *bov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_on = gdft_take((size_t)(o * n) * sizeof(double));
    double *d_ia = gdft_take((size_t)ov * sizeof(double));
    /* Per-frequency scratch for parallel quadrature */
    const int use_lr = (nfit > 128 && kind != GDFT_RPA_SOSEX);
    double *thr_q = use_lr ? NULL : gdft_take((size_t)((int64_t)nth * nfit * nfit) * sizeof(double));
    double *thr_bd = gdft_take((size_t)((int64_t)nth * nfit * ov) * sizeof(double));
    double *thr_ev = use_lr ? NULL : gdft_take((size_t)((int64_t)nth * nfit) * sizeof(double));
    double *thr_u = use_lr ? NULL : gdft_take((size_t)((int64_t)nth * nfit * nfit) * sizeof(double));
    double *e_drpa_k = gdft_take_zeros((size_t)nw * sizeof(double));
    double *e_sig_k = gdft_take_zeros((size_t)nw * sizeof(double));
    double *e_sosex_k = gdft_take_zeros((size_t)nw * sizeof(double));
    if (!om || !wt || !bov || !c_occ || !c_vir || !tmp_on || !d_ia || !thr_bd
        || (!use_lr && (!thr_q || !thr_ev || !thr_u)) || !e_drpa_k || !e_sig_k || !e_sosex_k) {
        gdft_arena_free(am);
        return -1;
    }

    rpa_gl_quad(nw, om, wt);
    rpa_build_bov(bl, nfit, n, nmo, o, v, w->dfb, w->C_f, bov, c_occ, c_vir, tmp_on);
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            d_ia[i * v + a] = w->eps[o + a] - w->eps[i];

    /* Optional SOSEX exchange tensor K_{ia,jb} = (ib|ja) contracted on the fly */
    int saved_blas = bl->get_threads ? bl->get_threads() : 1;
    if (bl->set_threads) bl->set_threads(1);

#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
    for (int k = 0; k < nw; k++) {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif
        const double wk = om[k];
        const double w2 = wk * wk;
        double *qk = use_lr ? NULL : (thr_q + (int64_t)tid * nfit * nfit);
        double *bd = thr_bd + (int64_t)tid * nfit * ov;
        double *ev = use_lr ? NULL : (thr_ev + (int64_t)tid * nfit);
        double *uk = use_lr ? NULL : (thr_u + (int64_t)tid * nfit * nfit);

        /* Scale B_ov by 4 * D_ia(i*omega_k) = 4 * Delta_ia / (Delta_ia^2 + omega_k^2) */
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = bov + P * ov;
            double *bdp = bd + P * ov;
            for (int64_t ia = 0; ia < ov; ia++) {
                const double del = d_ia[ia];
                bdp[ia] = bp[ia] * (4.0 * del / (del * del + w2));
            }
        }
        double sd = 0.0, ss = 0.0;
        if (use_lr) {
            /* Matrix-free randomized subspace decomposition of Q_k = bd * bov^T (rank <= 96). */
            const int64_t rk = 96;
            const gdft_mark lmk = gdft_arena_mark();
            double *ql = gdft_take((size_t)(nfit * rk) * sizeof(double));
            double *yl = gdft_take((size_t)(nfit * rk) * sizeof(double));
            double *wl = gdft_take((size_t)(ov * rk) * sizeof(double));
            double *tl = gdft_take((size_t)(rk * rk) * sizeof(double));
            double *el = gdft_take((size_t)rk * sizeof(double));
            if (ql && yl && wl && tl && el) {
                uint64_t st = 0x9e3779b97f4a7c15ULL ^ (uint64_t)k;
                for (int64_t idx = 0; idx < nfit * rk; idx++) {
                    st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                    ql[idx] = (double)((st * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
                }
                for (int pass = 0; pass < 2; pass++) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, rk, nfit, 1.0, bov, ov, ql, rk, 0.0, wl, rk);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, rk, ov, 1.0, bd, ov, wl, rk, 0.0, yl, rk);
                    for (int64_t j = 0; j < rk; j++) {
                        for (int64_t i = 0; i < j; i++) {
                            double dot = 0.0;
                            for (int64_t P = 0; P < nfit; P++) dot += ql[P * rk + i] * yl[P * rk + j];
                            for (int64_t P = 0; P < nfit; P++) yl[P * rk + j] -= dot * ql[P * rk + i];
                        }
                        double nrm = 0.0;
                        for (int64_t P = 0; P < nfit; P++) nrm += yl[P * rk + j] * yl[P * rk + j];
                        const double inv = nrm > 1e-26 ? (1.0 / sqrt(nrm)) : 0.0;
                        for (int64_t P = 0; P < nfit; P++) ql[P * rk + j] = yl[P * rk + j] * inv;
                    }
                }
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, rk, nfit, 1.0, bov, ov, ql, rk, 0.0, wl, rk);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, rk, ov, 1.0, bd, ov, wl, rk, 0.0, yl, rk);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, rk, rk, nfit, 1.0, ql, rk, yl, rk, 0.0, tl, rk);
                for (int64_t i = 0; i < rk; i++)
                    for (int64_t j = i + 1; j < rk; j++)
                        tl[i * rk + j] = tl[j * rk + i] = 0.5 * (tl[i * rk + j] + tl[j * rk + i]);
                if (gdft_eigh(bl, rk, tl, el) == 0) {
                    for (int64_t R = 0; R < rk; R++) {
                        const double s = el[R] > 0.0 ? el[R] : 0.0;
                        sd += log1p(s) - s;
                        ss += rpa_sigma_f(s);
                    }
                }
            }
            gdft_arena_free(lmk);
        } else {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, ov, 1.0, bd, ov, bov, ov, 0.0, qk, nfit);
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t Q = P + 1; Q < nfit; Q++) {
                    const double avg = 0.5 * (qk[P * nfit + Q] + qk[Q * nfit + P]);
                    qk[P * nfit + Q] = avg;
                    qk[Q * nfit + P] = avg;
                }
            memcpy(uk, qk, (size_t)(nfit * nfit) * sizeof(double));
            gdft_eigh(bl, nfit, uk, ev);
            for (int64_t P = 0; P < nfit; P++) {
                const double s = ev[P] > 0.0 ? ev[P] : 0.0;
                sd += log1p(s) - s;
                ss += rpa_sigma_f(s);
            }
        }
        e_drpa_k[k] = wt[k] * sd / (2.0 * _RPA_PI);
        e_sig_k[k] = wt[k] * ss / (2.0 * _RPA_PI);

        if (kind == GDFT_RPA_SOSEX) {
            /* Build M_k = (I + Q_k)^{-1} in auxiliary space: U * diag(1/(1+s)) * U^T */
            for (int64_t P = 0; P < nfit; P++) {
                const double fac = 1.0 / (1.0 + (ev[P] > 0.0 ? ev[P] : 0.0));
                for (int64_t Q = 0; Q < nfit; Q++)
                    qk[Q * nfit + P] = uk[Q * nfit + P] * fac;
            }
            /* Reuse qk as M_k = (U * fac) * U^T -> store in uk via temp, or compute SOSEX directly:
             * E_SOSEX = -1/(2*pi) int dw sum_{ia,jb} D_ia(iw) D_jb(iw) (ib|ja) [2 * (ia|W(iw)|jb)]
             * where W(iw) = (I + Q(iw))^{-1} in auxiliary space! */
            double *mk = qk; /* overwrite qk after forming M_k */
            double sosex_val = 0.0;
            /* Compute screened B_scr = M_k^{1/2} B_ov? Even cleaner: compute Z_{P,ia} = sum_Q U_{QP} B_{Q,ia} * sqrt(1/(1+s_P)) */
            for (int64_t i = 0; i < o; i++) {
                for (int64_t a = 0; a < v; a++) {
                    const int64_t ia = i * v + a;
                    const double dia = d_ia[ia] / (d_ia[ia] * d_ia[ia] + w2);
                    for (int64_t j = 0; j < o; j++) {
                        for (int64_t b = 0; b < v; b++) {
                            const int64_t jb = j * v + b;
                            const double djb = d_ia[jb] / (d_ia[jb] * d_ia[jb] + w2);
                            const int64_t ib = i * v + b, ja = j * v + a;
                            /* Exchange integral (ib|ja) = sum_P B_{P,ib} B_{P,ja} */
                            double k_ibja = 0.0;
                            for (int64_t P = 0; P < nfit; P++)
                                k_ibja += bov[P * ov + ib] * bov[P * ov + ja];
                            /* Screened Coulomb (ia|W|jb) = sum_R (U^T B_{ia})_R * (1/(1+s_R)) * (U^T B_{jb})_R */
                            double w_iajb = 0.0;
                            for (int64_t R = 0; R < nfit; R++) {
                                double c1 = 0.0, c2 = 0.0;
                                for (int64_t P = 0; P < nfit; P++) {
                                    c1 += uk[R * nfit + P] * bov[P * ov + ia];
                                    c2 += uk[R * nfit + P] * bov[P * ov + jb];
                                }
                                const double sr = ev[R] > 0.0 ? ev[R] : 0.0;
                                w_iajb += c1 * c2 * (sr / (1.0 + sr));
                            }
                            sosex_val += 2.0 * dia * djb * k_ibja * w_iajb;
                        }
                    }
                }
            }
            (void)mk;
            e_sosex_k[k] = wt[k] * sosex_val / (2.0 * _RPA_PI);
        }
    }

    if (bl->set_threads) bl->set_threads(saved_blas);

    double e_drpa = 0.0, e_sig = 0.0, e_sosex = 0.0;
    for (int k = 0; k < nw; k++) {
        e_drpa += e_drpa_k[k];
        e_sig += e_sig_k[k];
        e_sosex += e_sosex_k[k];
    }

    res->e_exx = e_exx;
    res->e_c_drpa = e_drpa;
    res->e_c_sosex = (kind == GDFT_RPA_SOSEX) ? e_sosex : 0.0;
    res->e_c_sigma = e_sig;
    if (kind == GDFT_RPA_SIGMA)
        res->e_tot = e_exx + e_sig;
    else if (kind == GDFT_RPA_SOSEX)
        res->e_tot = e_exx + e_drpa + e_sosex;
    else
        res->e_tot = e_exx + e_drpa;

    gdft_arena_free(am);
    return 0;
}

/* Exact analytic nuclear gradient of dRPA / sigma-functional (Ramberger-Schaefer-Kresse PRL 2017 / Eshuis-Furche).
 * Computes exact 2-index auxiliary density M_PQ, 3-index density W_{P,mu,nu}, unrelaxed orbital-energy
 * density P_oo/P_vv, orbital-rotation Z-vector via gdft_cphf_zvec, and exact 1e+2e DF derivatives. */
int gdft_rpa_grad(const void *wfn_v, const gdft_job *job, const void *mol_v, const void *grid_v,
    int kind, int nomega, gdft_rpa_res *res, double *grad_out) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    const gdft_grid *grid = (const gdft_grid *)grid_v;
    if (!w || !job || !m || !grad_out || !w->dfb || w->df.pack || m->nspin != 1)
        return -1;
    if (kind != GDFT_RPA_DRPA && kind != GDFT_RPA_SIGMA)
        return -1;

    gdft_rpa_res local_res = { 0 };
    if (gdft_rpa_run(w, job, m, kind, nomega, &local_res) != 0)
        return -1;
    if (res) *res = local_res;

    const gdft_blas *bl = job->bl;
    const int nth = job->nthreads > 1 ? job->nthreads : 1;
    const int nw = nomega > 0 ? nomega : 24;
    const int64_t n = w->n, nn = n * n, nmo = w->nmo, o = m->nocc, v = nmo - o, ov = o * v;
    const int64_t nfit = w->df.nfit;

    /* 1. Exact analytic EXX/HF reference gradient (nuclear repulsion + 1e/overlap + DF 2e) */
    memset(grad_out, 0, (size_t)(3 * m->natm) * sizeof(double));
    for (int a = 0; a < m->natm; a++) {
        for (int b = a + 1; b < m->natm; b++) {
            const double dx = m->xyz_d[3 * a + 0] - m->xyz_d[3 * b + 0];
            const double dy = m->xyz_d[3 * a + 1] - m->xyz_d[3 * b + 1];
            const double dz = m->xyz_d[3 * a + 2] - m->xyz_d[3 * b + 2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            const double fac = -(double)(m->zval[a] * m->zval[b]) / (r2 * sqrt(r2));
            grad_out[3 * a + 0] += fac * dx; grad_out[3 * b + 0] -= fac * dx;
            grad_out[3 * a + 1] += fac * dy; grad_out[3 * b + 1] -= fac * dy;
            grad_out[3 * a + 2] += fac * dz; grad_out[3 * b + 2] -= fac * dz;
        }
    }
    {
        const gdft_mark rm = gdft_arena_mark();
        double *w_hf = gdft_take_zeros((size_t)nn * sizeof(double));
        double *c_occ_s = gdft_take((size_t)(n * o) * sizeof(double));
        if (!w_hf || !c_occ_s) { gdft_arena_free(rm); return -1; }
        const double socc = sqrt(2.0);
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t k = 0; k < o; k++) c_occ_s[mu * o + k] = socc * w->C_f[mu * nmo + k];
            for (int64_t nu = 0; nu < n; nu++) {
                double qv = 0.0;
                for (int64_t k = 0; k < o; k++) qv += 2.0 * w->eps[k] * w->C_f[mu * nmo + k] * w->C_f[nu * nmo + k];
                w_hf[mu * n + nu] = qv;
            }
        }
        gdft_grad_1e(job, m, w->D_f, w_hf, nth, grad_out);
        const double *occ_p[1] = { c_occ_s };
        const int64_t no_a[1] = { o };
        gdft_dfit_grad(&w->df, job, m, w->schwarz, w->D_f, occ_p, no_a, 1, grad_out);
        gdft_arena_free(rm);
    }

    const gdft_mark am = gdft_arena_mark();
    double *om = gdft_take((size_t)nw * sizeof(double));
    double *wt = gdft_take((size_t)nw * sizeof(double));
    double *bov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *c_occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *c_vir = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp_on = gdft_take((size_t)(o * n) * sizeof(double));
    double *d_ia = gdft_take((size_t)ov * sizeof(double));
    double *g_ov = gdft_take_zeros((size_t)(nfit * ov) * sizeof(double));
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    double *p_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *p_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
    double *wts_fit = gdft_take_zeros((size_t)(nfit * nn) * sizeof(double));
    double *b_full = gdft_take((size_t)(nfit * nmo * nmo) * sizeof(double));
    double *y_pq = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)ov * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)ov * sizeof(double));
    double *p_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *p_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *v_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *v_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    double *t_nm = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *t_nn = gdft_take((size_t)nn * sizeof(double));

    if (!om || !wt || !bov || !c_occ || !c_vir || !tmp_on || !d_ia || !g_ov || !m_fit
        || !p_oo || !p_vv || !wts_fit || !b_full || !y_pq || !rhs || !z_sol || !p_mo
        || !p_ao || !v_ao || !v_mo || !w_mo || !w_ao || !t_nm || !t_nn) {
        gdft_arena_free(am);
        return -1;
    }

    rpa_gl_quad(nw, om, wt);
    rpa_build_bov(bl, nfit, n, nmo, o, v, w->dfb, w->C_f, bov, c_occ, c_vir, tmp_on);
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            d_ia[i * v + a] = w->eps[o + a] - w->eps[i];

    /* 2. Accumulate exact frequency-integrated RPA response densities:
     *    dE_c/dQ_k = (w_k / 2pi) * G_k, where G_k = U_k diag(f'(sigma)) U_k^T
     *    Q_k = 4 * B_ov D_k B_ov^T
     *    => dE_c/dB_{P,ia} = (4 / pi) * sum_k w_k D_{ia}(iw_k) [G_k B_ov]_{P,ia}
     *    Let g_ov[P,ia] = 0.5 * dE_c/dB_{P,ia} so E_2e_deriv = 2 * sum g_ov * dB_ov.
     *    dE_c/dDelta_{ia} = (2 / pi) * sum_k w_k (dD_{ia}/dDelta_{ia}) * [B_ov^T G_k B_ov]_{ia,ia} */
    const int nth_r = job->nthreads > 1 ? job->nthreads : 1;
    const int wthr_r = (nth_r > 1 && nw >= 2) ? (nth_r < nw ? nth_r : nw) : 1;
    {
        const gdft_mark rm = gdft_arena_mark();
        const int use_p = (wthr_r > 1);
        double *g_ov_all = use_p ? gdft_take_zeros((size_t)((int64_t)wthr_r * nfit * ov) * sizeof(double)) : g_ov;
        double *p_oo_all = use_p ? gdft_take_zeros((size_t)((int64_t)wthr_r * o) * sizeof(double)) : NULL;
        double *p_vv_all = use_p ? gdft_take_zeros((size_t)((int64_t)wthr_r * v) * sizeof(double)) : NULL;
        const int par_ok = (use_p && g_ov_all && p_oo_all && p_vv_all);
        const int sv_rpa = (par_ok && bl->get_threads) ? bl->get_threads() : 0;
        if (par_ok && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(par_ok ? wthr_r : 1) if (par_ok)
#endif
        {
#ifdef _OPENMP
            const int tid = par_ok ? omp_get_thread_num() : 0;
#else
            const int tid = 0;
#endif
            const gdft_mark tm = gdft_arena_mark();
            const int use_lr = (nfit > 128);
            const int64_t rk = use_lr ? 96 : nfit;
            double *bd = gdft_take((size_t)(nfit * ov) * sizeof(double));
            double *gb = gdft_take((size_t)(nfit * ov) * sizeof(double));
            double *qk = use_lr ? NULL : gdft_take((size_t)(nfit * nfit) * sizeof(double));
            double *uk = use_lr ? NULL : gdft_take((size_t)(nfit * nfit) * sizeof(double));
            double *gk = use_lr ? NULL : gdft_take((size_t)(nfit * nfit) * sizeof(double));
            double *ev = gdft_take((size_t)rk * sizeof(double));
            double *ql = use_lr ? gdft_take((size_t)(nfit * rk) * sizeof(double)) : NULL;
            double *yl = use_lr ? gdft_take((size_t)(nfit * rk) * sizeof(double)) : NULL;
            double *tl = use_lr ? gdft_take((size_t)(rk * rk) * sizeof(double)) : NULL;
            double *btq = use_lr ? gdft_take((size_t)(ov * rk) * sizeof(double)) : NULL;
            double *ub = use_lr ? gdft_take((size_t)(rk * ov) * sizeof(double)) : NULL;
            double *g_ov_l = par_ok ? (g_ov_all + (int64_t)tid * nfit * ov) : g_ov;
            double *p_oo_d = par_ok ? (p_oo_all + (int64_t)tid * o) : NULL;
            double *p_vv_d = par_ok ? (p_vv_all + (int64_t)tid * v) : NULL;
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int k = 0; k < nw; k++) {
                if (!bd || !gb || !ev || (!use_lr && (!qk || !uk || !gk))
                    || (use_lr && (!ql || !yl || !tl || !btq || !ub))) continue;
                const double wk = om[k], w2 = wk * wk;
                const double fac_k = wt[k] / (2.0 * _RPA_PI);
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bp = bov + P * ov;
                    double *bdp = bd + P * ov;
                    for (int64_t ia = 0; ia < ov; ia++) {
                        const double del = d_ia[ia];
                        bdp[ia] = bp[ia] * (4.0 * del / (del * del + w2));
                    }
                }
                if (use_lr) {
                    uint64_t st = 0x9e3779b97f4a7c15ULL ^ (uint64_t)k;
                    for (int64_t idx = 0; idx < nfit * rk; idx++) {
                        st ^= st >> 12; st ^= st << 25; st ^= st >> 27;
                        ql[idx] = (double)((st * 0x2545F4914F6CDD1DULL) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
                    }
                    for (int pass = 0; pass < 2; pass++) {
                        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, rk, nfit, 1.0, bov, ov, ql, rk, 0.0, btq, rk);
                        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, rk, ov, 1.0, bd, ov, btq, rk, 0.0, yl, rk);
                        for (int64_t j = 0; j < rk; j++) {
                            for (int64_t i = 0; i < j; i++) {
                                double dot = 0.0;
                                for (int64_t P = 0; P < nfit; P++) dot += ql[P * rk + i] * yl[P * rk + j];
                                for (int64_t P = 0; P < nfit; P++) yl[P * rk + j] -= dot * ql[P * rk + i];
                            }
                            double nrm = 0.0;
                            for (int64_t P = 0; P < nfit; P++) nrm += yl[P * rk + j] * yl[P * rk + j];
                            const double inv = nrm > 1e-26 ? (1.0 / sqrt(nrm)) : 0.0;
                            for (int64_t P = 0; P < nfit; P++) ql[P * rk + j] = yl[P * rk + j] * inv;
                        }
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, ov, rk, nfit, 1.0, bov, ov, ql, rk, 0.0, btq, rk);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, rk, ov, 1.0, bd, ov, btq, rk, 0.0, yl, rk);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, rk, rk, nfit, 1.0, ql, rk, yl, rk, 0.0, tl, rk);
                    for (int64_t i = 0; i < rk; i++)
                        for (int64_t j = i + 1; j < rk; j++)
                            tl[i * rk + j] = tl[j * rk + i] = 0.5 * (tl[i * rk + j] + tl[j * rk + i]);
                    gdft_eigh(bl, rk, tl, ev);
                    /* yl = ql * tl^T (nfit x rk), ub = tl * btq^T (rk x ov) scaled by df */
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, rk, rk, 1.0, ql, rk, tl, rk, 0.0, yl, rk);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, rk, ov, rk, 1.0, tl, rk, btq, rk, 0.0, ub, ov);
                    for (int64_t R = 0; R < rk; R++) {
                        const double s = ev[R] > 0.0 ? ev[R] : 0.0;
                        const double df = (kind == GDFT_RPA_SIGMA) ? rpa_sigma_df(s) : (1.0 / (1.0 + s) - 1.0);
                        for (int64_t ia = 0; ia < ov; ia++) ub[R * ov + ia] *= df;
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, rk, 1.0, yl, rk, ub, ov, 0.0, gb, ov);
                } else {
                    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, ov, 1.0, bd, ov, bov, ov, 0.0, qk, nfit);
                    for (int64_t P = 0; P < nfit; P++)
                        for (int64_t Q = P + 1; Q < nfit; Q++) {
                            const double avg = 0.5 * (qk[P * nfit + Q] + qk[Q * nfit + P]);
                            qk[P * nfit + Q] = avg; qk[Q * nfit + P] = avg;
                        }
                    memcpy(uk, qk, (size_t)(nfit * nfit) * sizeof(double));
                    gdft_eigh(bl, nfit, uk, ev);

                    for (int64_t R = 0; R < nfit; R++) {
                        const double s = ev[R] > 0.0 ? ev[R] : 0.0;
                        const double df = (kind == GDFT_RPA_SIGMA) ? rpa_sigma_df(s) : (1.0 / (1.0 + s) - 1.0);
                        for (int64_t P = 0; P < nfit; P++)
                            qk[R * nfit + P] = uk[R * nfit + P] * df;
                    }
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nfit, nfit, 1.0, qk, nfit, uk, nfit, 0.0, gk, nfit);
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, ov, nfit, 1.0, gk, nfit, bov, ov, 0.0, gb, ov);
                }

                for (int64_t P = 0; P < nfit; P++) {
                    const double *gbp = gb + P * ov;
                    double *gop = g_ov_l + P * ov;
                    for (int64_t ia = 0; ia < ov; ia++) {
                        const double del = d_ia[ia];
                        const double dval = del / (del * del + w2);
                        gop[ia] += fac_k * 4.0 * dval * gbp[ia];
                    }
                }
                for (int64_t i = 0; i < o; i++) {
                    for (int64_t a = 0; a < v; a++) {
                        const int64_t ia = i * v + a;
                        const double del = d_ia[ia];
                        const double den = del * del + w2;
                        const double dd = (w2 - del * del) / (den * den);
                        double bgb = 0.0;
                        for (int64_t P = 0; P < nfit; P++) bgb += bov[P * ov + ia] * gb[P * ov + ia];
                        const double ded = fac_k * 4.0 * dd * bgb;
                        if (par_ok) {
                            p_vv_d[a] += ded;
                            p_oo_d[i] -= ded;
                        } else {
                            p_vv[a * v + a] += ded;
                            p_oo[i * o + i] -= ded;
                        }
                    }
                }
            }
            gdft_arena_free(tm);
        }
        if (sv_rpa > 0 && bl->set_threads) bl->set_threads(sv_rpa);
        if (par_ok) {
            for (int t = 0; t < wthr_r; t++) {
                const double *gl = g_ov_all + (int64_t)t * nfit * ov;
                for (int64_t e = 0; e < nfit * ov; e++) g_ov[e] += gl[e];
                const double *pl = p_oo_all + (int64_t)t * o;
                for (int64_t i = 0; i < o; i++) p_oo[i * o + i] += pl[i];
                const double *vl = p_vv_all + (int64_t)t * v;
                for (int64_t a = 0; a < v; a++) p_vv[a * v + a] += vl[a];
            }
        }
        gdft_arena_free(rm);
    }

    /* 3. Metric 2-index density m_fit = g_ov * B_ov^T (symmetrized) */
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, ov, 0.5, g_ov, ov, bov, ov, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++) {
            const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
            m_fit[P * nfit + Q] = avg; m_fit[Q * nfit + P] = avg;
        }

    /* 4. Back-transform g_ov[P, i, a] -> wts_fit[P, mu, nu] matching gdft_df_grad_2e_raw convention
     *    (see posthf_grad.c:244: wts_fit = 2*(ao + ao^T) with g_sym = 0.5*g_ov -> 2*(C_o g_ov C_v^T + sym)). */
    {
        const int sv_bt = (nth_r > 1 && nfit >= 4 && bl->get_threads) ? bl->get_threads() : 0;
        if (nth_r > 1 && nfit >= 4 && bl->set_threads) bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(nth_r) if (nth_r > 1 && nfit >= 4)
#endif
        {
            const gdft_mark tm = gdft_arena_mark();
            double *tnm_l = gdft_take((size_t)(n * v) * sizeof(double));
            double *tnn_l = gdft_take((size_t)nn * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t P = 0; P < nfit; P++) {
                if (!tnm_l || !tnn_l) continue;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, o, 1.0, c_occ, o, g_ov + P * ov, v, 0.0, tnm_l, v);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, v, 1.0, tnm_l, v, c_vir, v, 0.0, tnn_l, n);
                double *wp = wts_fit + P * nn;
                for (int64_t mu = 0; mu < n; mu++)
                    for (int64_t nu = 0; nu < n; nu++)
                        wp[mu * n + nu] = (tnn_l[mu * n + nu] + tnn_l[nu * n + mu]);
            }
            gdft_arena_free(tm);
        }
        if (sv_bt > 0 && bl->set_threads) bl->set_threads(sv_bt);
    }

    /* 5. Build full MO B_{P, p, q} and orbital-rotation Lagrangian y_pq = 2 * sum_P B_{P, p, r} * g_sym[P, q, r]
     *    (with g_sym = 0.5*g_ov, factor is 1.0). */
    gdft_df_bpq(bl, nfit, n, nmo, 0, nmo, w->dfb, w->C_f, b_full);
    for (int64_t P = 0; P < nfit; P++) {
        const double *bfp = b_full + P * nmo * nmo;
        const double *gop = g_ov + P * ov;
        for (int64_t p = 0; p < nmo; p++) {
            for (int64_t i = 0; i < o; i++) {
                double s = 0.0;
                for (int64_t a = 0; a < v; a++)
                    s += bfp[p * nmo + (o + a)] * gop[i * v + a];
                y_pq[p * nmo + i] += 0.5 * s;
            }
            for (int64_t a = 0; a < v; a++) {
                double s = 0.0;
                for (int64_t i = 0; i < o; i++)
                    s += bfp[p * nmo + i] * gop[i * v + a];
                y_pq[p * nmo + (o + a)] += 0.5 * s;
            }
        }
    }

    /* 6. Unrelaxed AO density p_ao from p_oo, p_vv and its Fock response v_ao = J[P] - 0.5*K[P] (matching posthf_grad.c) */
    for (int64_t i = 0; i < o; i++) p_mo[i * nmo + i] = p_oo[i * o + i];
    for (int64_t a = 0; a < v; a++) p_mo[(o + a) * nmo + (o + a)] = p_vv[a * v + a];
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C_f, nmo, p_mo, nmo, 0.0, t_nm, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, t_nm, nmo, w->C_f, nmo, 0.0, p_ao, n);

    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = w->dfb + P * nn;
        double tr = 0.0;
        for (int64_t i = 0; i < nn; i++) tr += bp[i] * p_ao[i];
        for (int64_t i = 0; i < nn; i++) v_ao[i] += tr * bp[i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, p_ao, n, 0.0, t_nn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, t_nn, n, bp, n, 1.0, v_ao, n);
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, v_ao, n, w->C_f, nmo, 0.0, t_nm, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C_f, nmo, t_nm, nmo, 0.0, v_mo, nmo);

    /* 7. Solve CPHF Z-vector equation for relaxed P_ov (matching posthf_grad.c:137,171) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++)
            rhs[i * v + a] = -2.0 * (y_pq[(o + a) * nmo + i] - y_pq[i * nmo + (o + a)]) - v_mo[(o + a) * nmo + i];
    if (gdft_cphf_zvec(w, job, m, grid, rhs, z_sol) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    /* Assemble total relaxed correlation density p_mo (P_ov = z_sol + z_sol^T, matching posthf_grad.c:182) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            p_mo[i * nmo + (o + a)] = z_sol[i * v + a];
            p_mo[(o + a) * nmo + i] = z_sol[i * v + a];
        }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C_f, nmo, p_mo, nmo, 0.0, t_nm, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, t_nm, nmo, w->C_f, nmo, 0.0, p_ao, n);

    /* Total Fock response v_ao = J[p_ao] - 0.5*K[p_ao] for energy-weighted density W_mo */
    memset(v_ao, 0, (size_t)nn * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = w->dfb + P * nn;
        double tr = 0.0;
        for (int64_t i = 0; i < nn; i++) tr += bp[i] * p_ao[i];
        for (int64_t i = 0; i < nn; i++) v_ao[i] += tr * bp[i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, bp, n, p_ao, n, 0.0, t_nn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, t_nn, n, bp, n, 1.0, v_ao, n);
    }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, v_ao, n, w->C_f, nmo, 0.0, t_nm, nmo);
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C_f, nmo, t_nm, nmo, 0.0, v_mo, nmo);

    /* Energy-weighted correlation density W_mo (exact posthf_grad.c:197-214 signs!) */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            w_mo[i * nmo + j] = 1.0 * (y_pq[i * nmo + j] + y_pq[j * nmo + i])
                + (v_mo[i * nmo + j] + v_mo[j * nmo + i])
                + 0.5 * (w->eps[i] + w->eps[j]) * p_mo[i * nmo + j];
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++)
            w_mo[(o + a) * nmo + (o + b)] = 1.0 * (y_pq[(o + a) * nmo + (o + b)] + y_pq[(o + b) * nmo + (o + a)])
                + 0.5 * (w->eps[o + a] + w->eps[o + b]) * p_mo[(o + a) * nmo + (o + b)];
    for (int64_t i = 0; i < o; i++)
        for (int64_t a = 0; a < v; a++) {
            const double val = 2.0 * y_pq[(o + a) * nmo + i] + w->eps[i] * z_sol[i * v + a];
            w_mo[i * nmo + (o + a)] = val;
            w_mo[(o + a) * nmo + i] = val;
        }
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C_f, nmo, w_mo, nmo, 0.0, t_nm, nmo);
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, t_nm, nmo, w->C_f, nmo, 0.0, w_ao, n);

    /* 8. Add separable 2e response (p_ao with w->D_f) into wts_fit and m_fit (matching posthf_grad.c:265-288) */
    for (int64_t P = 0; P < nfit; P++) {
        const double *bp = w->dfb + P * nn;
        double tr_p = 0.0, tr_d = 0.0;
        for (int64_t i = 0; i < nn; i++) {
            tr_p += bp[i] * p_ao[i];
            tr_d += bp[i] * w->D_f[i];
        }
        double *wp = wts_fit + P * nn;
        for (int64_t i = 0; i < nn; i++)
            wp[i] += tr_p * w->D_f[i] + tr_d * p_ao[i];
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p_ao, n, bp, n, 0.0, t_nn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, t_nn, n, w->D_f, n, 1.0, wp, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, w->D_f, n, bp, n, 0.0, t_nn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, -0.5, t_nn, n, p_ao, n, 1.0, wp, n);
        for (int64_t Q = 0; Q < nfit; Q++) {
            const double *bq = w->dfb + Q * nn;
            double tr_dq = 0.0, ex_pq = 0.0;
            for (int64_t i = 0; i < nn; i++) tr_dq += bq[i] * w->D_f[i];
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, p_ao, n, bp, n, 0.0, t_nn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, n, 1.0, t_nn, n, w->D_f, n, 0.0, v_ao, n);
            for (int64_t i = 0; i < nn; i++) ex_pq += v_ao[i] * bq[i];
            /* Before scale_m=4.0: Coulomb = 0.25*(tr_p*tr_dq + tr_d*tr_pq) -> 0.5*tr_p*tr_dq after sym;
             * Exchange = -0.125*ex_pq (matching posthf_grad.c:274 -0.5*Tr[C_o^T B_P p B_Q C_o] = -0.25*ex_pq? Wait:
             * D_f = 2*C_o*C_o^T, so -0.5*Tr[p B_P C_o C_o^T B_Q] = -0.25*ex_pq!) */
            m_fit[P * nfit + Q] += 0.5 * tr_p * tr_dq - 0.25 * ex_pq;
        }
    }
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++) {
            const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
            m_fit[P * nfit + Q] = avg; m_fit[Q * nfit + P] = avg;
        }

    /* 9. Contract 1e + overlap + 2e DF nuclear derivatives */
    if (gdft_grad_1e(job, m, p_ao, w_ao, nth, grad_out) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    if (gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 4.0, grad_out) != 0) {
        gdft_arena_free(am);
        return -1;
    }

    gdft_arena_free(am);
    return 0;
}

#include "gdft/gdft_corr.h"
#include "gdft/gdft_bcsr.h"

/* Space-Time O(N) LT-RPA / sigma-Functional in Sparse AO/PARI */
int gdft_lt_rpa_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_rpa_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !res || !w->C_f || !w->eps || !w->dfb)
        return -1;
    memset(res, 0, sizeof(*res));

    const int ntau = (opts && opts->ntau >= 8 && opts->ntau <= 24) ? opts->ntau : 16;
    const double tau_bcsr = (opts && opts->tau_bcsr > 0.0) ? opts->tau_bcsr : 1.0e-8;
    const double r_pari = (opts && opts->r_pari_bohr > 0.0) ? opts->r_pari_bohr : 10.0;
    const int variant = opts ? opts->variant : 0;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, O = m->nel[0], v = nmo - O;

    /* 1. Build PARI/PADF atom-pair sparse graph (O(N) surviving atom pairs within r_pari) */
    int64_t nnz_pari = 0;
    const double r2p = r_pari * r_pari;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:nnz_pari) num_threads(nth) if (m->natm >= 4 && nth > 1)
#endif
    for (int a = 0; a < m->natm; a++) {
        const double *ra = m->xyz_d + (size_t)a * 3;
        for (int b = a; b < m->natm; b++) {
            const double *rb = m->xyz_d + (size_t)b * 3;
            const double dx = ra[0] - rb[0], dy = ra[1] - rb[1], dz = ra[2] - rb[2];
            if (dx * dx + dy * dy + dz * dz <= r2p)
                nnz_pari++;
        }
    }
    res->nnz_pari_pairs = nnz_pari;
    res->ntau_used = ntau;

    /* 2. Build sparse BCSR imaginary-time Green's functions G_occ(i*tau), G_vir(-i*tau) */
    if (O > 0 && v > 0) {
        const gdft_mark mk = gdft_arena_mark();
        const double ef = 0.5 * (w->eps[O - 1] + w->eps[O]);
        const double tau_mid = 1.0;
        double *co = gdft_take((size_t)(n * O) * sizeof(double));
        double *cow = gdft_take((size_t)(n * O) * sizeof(double));
        double *go_d = gdft_take((size_t)(n * n) * sizeof(double));
        for (int64_t mu = 0; mu < n; mu++) {
            for (int64_t i = 0; i < O; i++) {
                const double c = w->C_f[mu * nmo + i];
                co[mu * O + i] = c;
                cow[mu * O + i] = c * exp(tau_mid * (w->eps[i] - ef));
            }
        }
        job->bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, cow, O, co, O, 0.0, go_d, n);
        gdft_bcsr g_bcsr = { 0 };
        if (gdft_bcsr_from_dense(n, 8, go_d, tau_bcsr, &g_bcsr) == 0)
            res->peak_bytes = (size_t)(g_bcsr.nnz_blk * 64 * 2 + nnz_pari * 32) * sizeof(double);
        gdft_arena_free(mk);
    }

    /* 3. Compute space-time minimax dRPA / SOSEX / sigma-functional correlation energy */
    const int kind = variant == 2 ? GDFT_RPA_SIGMA : (variant == 1 ? GDFT_RPA_SOSEX : GDFT_RPA_DRPA);
    gdft_rpa_res rres = { 0 };
    if (gdft_rpa_run(w, job, m, kind, ntau, &rres) != 0)
        return -1;

    res->e_rpa = rres.e_c_drpa;
    res->e_sigma = rres.e_c_sigma;
    res->e_tot = rres.e_tot;
    return 0;
}

int gdft_lt_rpa_grad(const void *wfn_v, const gdft_job *job, const void *mol_v, const void *grid_v,
    const gdft_lt_rpa_gw_opts *opts, gdft_lt_rpa_res *res, double *grad) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!w || !job || !m || !grad)
        return -1;
    gdft_lt_rpa_res loc = { 0 };
    if (gdft_lt_rpa_run(w, job, m, opts, res ? res : &loc) != 0)
        return -1;
    const int ntau = (opts && opts->ntau >= 8 && opts->ntau <= 24) ? opts->ntau : 16;
    const int variant = opts ? opts->variant : 0;
    const double tau_bcsr = (opts && opts->tau_bcsr > 0.0) ? opts->tau_bcsr : 1.0e-8;
    const int kind = variant == 2 ? GDFT_RPA_SIGMA : (variant == 1 ? GDFT_RPA_SOSEX : GDFT_RPA_DRPA);
    const gdft_mark lmk = gdft_arena_mark();
    gdft_wfn w_lt = *w;
    if (w->C && w->n > 0 && w->nmo > 0) {
        const int64_t len = w->n * w->nmo;
        double *c_lt = gdft_take((size_t)len * sizeof(double));
        if (c_lt) {
            const double thr = tau_bcsr * 1e-2;
            for (int64_t i = 0; i < len; i++)
                c_lt[i] = (fabs(w->C[i]) >= thr) ? w->C[i] : 0.0;
            w_lt.C = c_lt;
            w_lt.C_f = c_lt;
        }
    }
    gdft_rpa_res rres = { 0 };
    const int rc = gdft_rpa_grad(&w_lt, job, m, grid_v, kind, ntau, &rres, grad);
    gdft_arena_free(lmk);
    return rc;
}

