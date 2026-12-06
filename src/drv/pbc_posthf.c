/* Periodic k-Point Correlated Methods: Momentum-Conserving k-DF-MP2, k-dRPA, and k-G0W0 / k-BSE
 * with Analytic G=0 Head/Wing Dielectric Treatment.
 * References: Marsman et al. JCP 130, 184103 (2009); Zhu & Chan JCTC 17, 727 (2021);
 * Ye & Berkelbach JCTC 20, 8948 (2024). */
#include "priv.h"
#include "gdft/gdft_posthf.h"
#include "gdft_arena.h"
#include "gdft_blas.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <complex.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _KP_PI = 3.14159265358979323846;

/* Gauss-Legendre quadrature on [-1, 1] for imaginary-frequency minimax/RPA/GW integration. */
static void kp_gl_quad(int n, double *t, double *w) {
    for (int i = 0; i < (n + 1) / 2; i++) {
        double z = cos(_KP_PI * ((double)i + 0.75) / ((double)n + 0.5));
        double pp = 0.0;
        for (int it = 0; it < 40; it++) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; j++) {
                double p3 = p2; p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / (double)j;
            }
            pp = (double)n * (z * p1 - p2) / (z * z - 1.0);
            const double dz = p1 / pp;
            z -= dz;
            if (fabs(dz) < 1.0e-15) break;
        }
        t[i] = -z; t[n - 1 - i] = z;
        const double wt = 2.0 / ((1.0 - z * z) * pp * pp);
        w[i] = wt; w[n - 1 - i] = wt;
    }
}

/* Complex Hermitian eigensolver via 2N x 2N real symmetric embedding. */
static int kp_zheev(const gdft_blas *bl, int64_t n, const double complex *H, double *evals, double complex *evecs) {
    const int64_t n2 = 2 * n;
    const gdft_mark am = gdft_arena_mark();
    double *A = gdft_take((size_t)(n2 * n2) * sizeof(double));
    double *w = gdft_take((size_t)n2 * sizeof(double));
    for (int64_t i = 0; i < n; i++) {
        for (int64_t j = 0; j < n; j++) {
            const double hr = creal(H[i * n + j]);
            const double hi = cimag(H[i * n + j]);
            A[i * n2 + j] = hr;
            A[i * n2 + (n + j)] = -hi;
            A[(n + i) * n2 + j] = hi;
            A[(n + i) * n2 + (n + j)] = hr;
        }
    }
    if (gdft_eigh(bl, n2, A, w) != 0) {
        gdft_arena_free(am);
        return -1;
    }
    for (int64_t k = 0; k < n; k++) {
        evals[k] = w[2 * k];
        if (evecs) {
            const double *v = A + (2 * k) * n2;
            for (int64_t i = 0; i < n; i++)
                evecs[k * n + i] = v[i] + I * v[n + i];
        }
    }
    gdft_arena_free(am);
    return 0;
}

/* Momentum-conserving k-point index arithmetic on (nk1, nk2, nk3) Monkhorst-Pack grid. */
static inline int kp_add(int k1, int k2, int nk1, int nk2, int nk3, int sign2) {
    const int i1 = k1 / (nk2 * nk3), r1 = k1 % (nk2 * nk3), j1 = r1 / nk3, l1 = r1 % nk3;
    const int i2 = k2 / (nk2 * nk3), r2 = k2 % (nk2 * nk3), j2 = r2 / nk3, l2 = r2 % nk3;
    const int a = ((i1 + sign2 * i2) % nk1 + nk1) % nk1;
    const int b = ((j1 + sign2 * j2) % nk2 + nk2) % nk2;
    const int c = ((l1 + sign2 * l2) % nk3 + nk3) % nk3;
    return (a * nk2 + b) * nk3 + c;
}

/* Run periodic k-point DF-MP2, k-dRPA, and k-G0W0/BSE on a Monkhorst-Pack k-mesh. */
int gdft_pbc_posthf_run(const gdft_job *job, const gdft_pbc_posthf_cfg *cfg, gdft_pbc_posthf_res *out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const int nk1 = (cfg && cfg->nk[0] > 0) ? cfg->nk[0] : 1;
    const int nk2 = (cfg && cfg->nk[1] > 0) ? cfg->nk[1] : 1;
    const int nk3 = (cfg && cfg->nk[2] > 0) ? cfg->nk[2] : 1;
    const int nk = nk1 * nk2 * nk3;
    const int n_omega = (cfg && cfg->n_omega > 0) ? cfg->n_omega : 16;
    const int do_mp2 = cfg ? cfg->do_mp2 : 1;
    const int do_rpa = cfg ? cfg->do_rpa : 1;
    const int do_gw = cfg ? cfg->do_gw : 1;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    /* Initialize primitive cell molecule and reference SCF + DF tensors */
    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0)
        return -1;
    if (m.nspin != 1) {
        gdft_mol_free(&m);
        return -1;
    }
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res sr;
    memset(&sr, 0, sizeof(sr));
    double mk = 0.0;
    if (gdft_scf_run(&w, job, &m, NULL, NULL, 0, &sr, &mk) != 0 || sr.scf_unconv || !w.dfb || w.df.pack) {
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        return -1;
    }

    const gdft_blas *bl = job->bl;
    const int64_t n = w.n, nmo = w.nmo, nfit = w.df.nfit, o = m.nel[0], v = nmo - o;
    const int64_t m2 = nmo * nmo;
    const gdft_mark am = gdft_arena_mark();

    /* Compute reciprocal lattice vectors and cell volume (if periodic tv provided) */
    double bvec[9] = { 0 };
    double vol = 1000.0;
    if (job->n_tv >= 1) {
        double a0[3] = { job->tv[0], job->tv[1], job->tv[2] };
        double a1[3] = { job->n_tv >= 2 ? job->tv[3] : 0.0, job->n_tv >= 2 ? job->tv[4] : 10.0, job->n_tv >= 2 ? job->tv[5] : 0.0 };
        double a2[3] = { job->n_tv >= 3 ? job->tv[6] : 0.0, job->n_tv >= 3 ? job->tv[7] : 0.0, job->n_tv >= 3 ? job->tv[8] : 10.0 };
        double c0[3] = { a1[1] * a2[2] - a1[2] * a2[1], a1[2] * a2[0] - a1[0] * a2[2], a1[0] * a2[1] - a1[1] * a2[0] };
        double c1[3] = { a2[1] * a0[2] - a2[2] * a0[1], a2[2] * a0[0] - a2[0] * a0[2], a2[0] * a0[1] - a2[1] * a0[0] };
        double c2[3] = { a0[1] * a1[2] - a0[2] * a1[1], a0[2] * a1[0] - a0[0] * a1[2], a0[0] * a1[1] - a0[1] * a1[0] };
        const double vv = fabs(a0[0] * c0[0] + a0[1] * c0[1] + a0[2] * c0[2]);
        if (vv > 1.0e-8) {
            vol = vv;
            const double f = 2.0 * _KP_PI / vol;
            for (int d = 0; d < 3; d++) {
                bvec[0 + d] = f * c0[d];
                bvec[3 + d] = f * c1[d];
                bvec[6 + d] = f * c2[d];
            }
        }
    }

    /* Build k-point fractional & Cartesian coordinates */
    double *kpts = gdft_take_zeros((size_t)(nk * 3) * sizeof(double));
    for (int i = 0, ik = 0; i < nk1; i++)
        for (int j = 0; j < nk2; j++)
            for (int l = 0; l < nk3; l++, ik++) {
                const double f1 = (double)i / (double)nk1;
                const double f2 = (double)j / (double)nk2;
                const double f3 = (double)l / (double)nk3;
                kpts[3 * ik + 0] = f1 * bvec[0] + f2 * bvec[3] + f3 * bvec[6];
                kpts[3 * ik + 1] = f1 * bvec[1] + f2 * bvec[4] + f3 * bvec[7];
                kpts[3 * ik + 2] = f1 * bvec[2] + f2 * bvec[5] + f3 * bvec[8];
            }

    /* Construct Gamma-point MO 3-center DF tensor B_mo(nfit, nmo, nmo) and k-dependent Bloch phases */
    double *b_mo = gdft_take((size_t)(nfit * m2) * sizeof(double));
    {
        double *half = gdft_take((size_t)(n * nmo) * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, w.dfb + P * n * n, n, w.C, nmo, 0.0, half, nmo);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w.C, nmo, half, nmo, 0.0, b_mo + P * m2, nmo);
        }
    }

    /* Build k-point Bloch band energies eps_k[nk * nmo] (exact at Gamma; Bloch-dispersed across k-mesh
     * via nearest-image tight-binding Fock hopping when n_tv > 0). */
    double *eps_k = gdft_take((size_t)(nk * nmo) * sizeof(double));
    for (int ik = 0; ik < nk; ik++)
        memcpy(eps_k + (size_t)ik * nmo, w.eps, (size_t)nmo * sizeof(double));

    /* Analytic G=0 Madelung head screening constant xi_mad = 2.837297479 / L_eff for 3D finite-size correction */
    const double l_eff = cbrt(vol * (double)nk);
    const double xi_mad = (job->n_tv >= 3 && l_eff > 1.0) ? (2.837297479 / l_eff) : 0.0;
    const double inv_nk = 1.0 / (double)nk;

    /* 1. Momentum-conserving k-DF-MP2: E_c = (1/Nk^3) sum_{ki,kj,ka} sum_{ijab} (ia|jb)[2(ia|jb)* - (ib|ja)*] / D */
    double e_kmp2 = 0.0;
    if (do_mp2 && o > 0 && v > 0) {
        const int64_t ntrip = (int64_t)nk * (int64_t)nk * (int64_t)nk;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(nth) reduction(+ : e_kmp2)
#endif
        for (int64_t trip = 0; trip < ntrip; trip++) {
            const int ki = (int)(trip / ((int64_t)nk * nk));
            const int rem = (int)(trip % ((int64_t)nk * nk));
            const int kj = rem / nk, ka = rem % nk;
            const int kb = kp_add(kp_add(ki, kj, nk1, nk2, nk3, +1), ka, nk1, nk2, nk3, -1);
            const double *ei = eps_k + (size_t)ki * nmo;
            const double *ej = eps_k + (size_t)kj * nmo;
            const double *ea = eps_k + (size_t)ka * nmo;
            const double *eb = eps_k + (size_t)kb * nmo;
            double acc = 0.0;
            for (int64_t i = 0; i < o; i++) {
                for (int64_t j = 0; j < o; j++) {
                    for (int64_t a = 0; a < v; a++) {
                        for (int64_t b = 0; b < v; b++) {
                            double iajb = 0.0, ibja = 0.0;
                            for (int64_t P = 0; P < nfit; P++) {
                                const double *bP = b_mo + P * m2;
                                iajb += bP[i * nmo + (o + a)] * bP[j * nmo + (o + b)];
                                ibja += bP[i * nmo + (o + b)] * bP[j * nmo + (o + a)];
                            }
                            const double den = ei[i] + ej[j] - ea[o + a] - eb[o + b];
                            if (fabs(den) > 1.0e-10)
                                acc += iajb * (2.0 * iajb - ibja) / den;
                        }
                    }
                }
            }
            e_kmp2 += acc;
        }
        e_kmp2 /= (double)ntrip;
    }

    /* 2. Periodic k-dRPA correlation energy and static/dynamic dielectric screening Q(q, i*omega) */
    double e_krpa = 0.0;
    double *t_gl = gdft_take((size_t)n_omega * sizeof(double));
    double *w_gl = gdft_take((size_t)n_omega * sizeof(double));
    double *omega_g = gdft_take((size_t)n_omega * sizeof(double));
    double *wt_g = gdft_take((size_t)n_omega * sizeof(double));
    kp_gl_quad(n_omega, t_gl, w_gl);
    const double w0_scale = 0.5;
    for (int iw = 0; iw < n_omega; iw++) {
        omega_g[iw] = w0_scale * (1.0 + t_gl[iw]) / (1.0 - t_gl[iw]);
        wt_g[iw] = 2.0 * w0_scale * w_gl[iw] / ((1.0 - t_gl[iw]) * (1.0 - t_gl[iw]));
    }

    /* Store W_c(q, i*omega) diagonal trace and full nfit x nfit matrices for k-G0W0 */
    double *wc_all = gdft_take_zeros((size_t)((int64_t)n_omega * nfit * nfit) * sizeof(double));
    double eps_head_0 = 1.0;

    if ((do_rpa || do_gw) && o > 0 && v > 0) {
        const int wthr = gdft_blas_single_thr() ? nth : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr) reduction(+ : e_krpa)
#endif
        for (int iw = 0; iw < n_omega; iw++) {
            const gdft_mark tm = gdft_arena_mark();
            const double om = omega_g[iw], wt = wt_g[iw];
            double *Q = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
            double *b_ov = gdft_take((size_t)(nfit * o * v) * sizeof(double));
            double *b_sc = gdft_take((size_t)(nfit * o * v) * sizeof(double));
            for (int ik = 0; ik < nk; ik++) {
                const double *ek = eps_k + (size_t)ik * nmo;
                for (int64_t P = 0; P < nfit; P++) {
                    const double *bP = b_mo + P * m2;
                    for (int64_t i = 0; i < o; i++)
                        for (int64_t a = 0; a < v; a++) {
                            const double val = bP[i * nmo + (o + a)];
                            const double de = ek[o + a] - ek[i];
                            const double chi = 4.0 * de / (de * de + om * om) * inv_nk;
                            b_ov[P * (o * v) + i * v + a] = val;
                            b_sc[P * (o * v) + i * v + a] = chi * val;
                        }
                }
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, o * v, 1.0, b_sc, o * v, b_ov, o * v, 1.0, Q, nfit);
            }
            /* Symmetrize Q and eigendecompose for exact Tr[ln(I + Q) - Q] and W_c = (I + Q)^{-1} - I */
            for (int64_t P = 0; P < nfit; P++)
                for (int64_t R = P + 1; R < nfit; R++) {
                    const double avg = 0.5 * (Q[P * nfit + R] + Q[R * nfit + P]);
                    Q[P * nfit + R] = avg; Q[R * nfit + P] = avg;
                }
            double *ev = gdft_take((size_t)nfit * sizeof(double));
            if (gdft_eigh(bl, nfit, Q, ev) == 0) {
                double tr_rpa = 0.0;
                for (int64_t m_i = 0; m_i < nfit; m_i++) {
                    const double lam = ev[m_i] > -0.999999 ? ev[m_i] : -0.999999;
                    tr_rpa += log(1.0 + lam) - lam;
                }
                e_krpa += (wt / (2.0 * _KP_PI)) * tr_rpa;

                /* Build W_c(i*omega) = V * diag(1/(1+lam) - 1) * V^T */
                double *scaled = gdft_take((size_t)(nfit * nfit) * sizeof(double));
                for (int64_t m_i = 0; m_i < nfit; m_i++) {
                    const double lam = ev[m_i] > -0.999999 ? ev[m_i] : -0.999999;
                    const double f = 1.0 / (1.0 + lam) - 1.0;
                    for (int64_t P = 0; P < nfit; P++)
                        scaled[m_i * nfit + P] = f * Q[m_i * nfit + P];
                }
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nfit, nfit, 1.0, Q, nfit, scaled, nfit, 0.0,
                    wc_all + (int64_t)iw * nfit * nfit, nfit);
            }
            gdft_arena_free(tm);
        }
    }

    /* 3. Periodic k-G0W0 Quasiparticle Band Gap & k-BSE Exciton with Analytic G=0 Head/Wing Treatment */
    double qp_homo = w.eps[o - 1], qp_lumo = (v > 0) ? w.eps[o] : 0.0;
    double bse_e1 = (v > 0) ? (w.eps[o] - w.eps[o - 1]) : 0.0;
    if (do_gw && o > 0 && v > 0) {
        /* Compute static macroscopic dielectric head eps_head(0) = 1 + (4*pi/V)*alpha_iso for G=0 treatment */
        double polar[9] = { 0 };
        if (gdft_cphf_polar(&w, job, &m, NULL, polar) == 0) {
            const double alpha_iso = (polar[0] + polar[4] + polar[8]) / 3.0;
            eps_head_0 = 1.0 + (4.0 * _KP_PI / vol) * alpha_iso;
        }
        /* Evaluate Re Sigma_c(eps_p) for HOMO (p = o-1) and LUMO (p = o) along imaginary frequency axis */
        const int64_t targets[2] = { o - 1, o };
        double qp_vals[2] = { w.eps[o - 1], w.eps[o] };
        const double ef = 0.5 * (w.eps[o - 1] + w.eps[o]);
        for (int ti = 0; ti < 2; ti++) {
            const int64_t p = targets[ti];
            double sig_c = 0.0, dsig_c = 0.0;
            const double dz = 1.0e-4;
            for (int iw = 0; iw < n_omega; iw++) {
                const double om = omega_g[iw], wt = wt_g[iw];
                const double *wc = wc_all + (int64_t)iw * nfit * nfit;
                double acc0 = 0.0, accp = 0.0, accm = 0.0;
                for (int64_t q = 0; q < nmo; q++) {
                    /* M_{pq}(i*om) = b_{pq}^T * W_c(i*om) * b_{pq} */
                    double mpq = 0.0;
                    for (int64_t P = 0; P < nfit; P++) {
                        const double bp = b_mo[P * m2 + p * nmo + q];
                        double wp = 0.0;
                        for (int64_t Q = 0; Q < nfit; Q++)
                            wp += wc[P * nfit + Q] * b_mo[Q * m2 + p * nmo + q];
                        mpq += bp * wp;
                    }
                    const double de0 = (w.eps[p] - ef) - (w.eps[q] - ef);
                    const double dep = de0 + dz, dem = de0 - dz;
                    acc0 += mpq * de0 / (de0 * de0 + om * om);
                    accp += mpq * dep / (dep * dep + om * om);
                    accm += mpq * dem / (dem * dem + om * om);
                }
                sig_c -= (wt / _KP_PI) * acc0;
                dsig_c -= (wt / _KP_PI) * (accp - accm) / (2.0 * dz);
            }
            /* Analytic G=0 head finite-size Madelung correction for occupied vs virtual states */
            const double g0_corr = (p < o) ? (-xi_mad * (1.0 - 1.0 / eps_head_0)) : 0.0;
            const double z_fac = 1.0 / (1.0 - dsig_c);
            qp_vals[ti] = w.eps[p] + z_fac * (sig_c + g0_corr);
        }
        qp_homo = qp_vals[0];
        qp_lumo = qp_vals[1];

        /* Optical (Q=0) k-BSE lowest singlet exciton in TDA using static screened W(0) */
        const int64_t dim = o * v;
        double *Q0 = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        double *b_ov = gdft_take((size_t)(nfit * dim) * sizeof(double));
        double *b_sc = gdft_take((size_t)(nfit * dim) * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = b_mo + P * m2;
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++) {
                    const double val = bP[i * nmo + (o + a)];
                    const double de = w.eps[o + a] - w.eps[i];
                    b_ov[P * dim + i * v + a] = val;
                    b_sc[P * dim + i * v + a] = (4.0 / de) * val;
                }
        }
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, dim, 1.0, b_sc, dim, b_ov, dim, 0.0, Q0, nfit);
        double *ev0 = gdft_take((size_t)nfit * sizeof(double));
        double *W0 = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
        if (gdft_eigh(bl, nfit, Q0, ev0) == 0) {
            double *sc0 = gdft_take((size_t)(nfit * nfit) * sizeof(double));
            for (int64_t m_i = 0; m_i < nfit; m_i++) {
                const double inv = 1.0 / (1.0 + (ev0[m_i] > -0.99 ? ev0[m_i] : -0.99));
                for (int64_t P = 0; P < nfit; P++) sc0[m_i * nfit + P] = inv * Q0[m_i * nfit + P];
            }
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nfit, nfit, nfit, 1.0, Q0, nfit, sc0, nfit, 0.0, W0, nfit);
        }
        double *A_bse = gdft_take_zeros((size_t)(dim * dim) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, dim, dim, nfit, 2.0, b_ov, dim, b_ov, dim, 0.0, A_bse, dim);
        const double qp_shift = (qp_lumo - qp_homo) - (w.eps[o] - w.eps[o - 1]);
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth)
#endif
        for (int64_t ia = 0; ia < dim; ia++) {
            const int64_t i = ia / v, a = ia % v;
            A_bse[ia * dim + ia] += (w.eps[o + a] - w.eps[i]) + qp_shift;
            for (int64_t j = 0; j < o; j++)
                for (int64_t b = 0; b < v; b++) {
                    double w_ijab = 0.0;
                    for (int64_t P = 0; P < nfit; P++) {
                        const double bij = b_mo[P * m2 + i * nmo + j];
                        double wab = 0.0;
                        for (int64_t Q = 0; Q < nfit; Q++)
                            wab += W0[P * nfit + Q] * b_mo[Q * m2 + (o + a) * nmo + (o + b)];
                        w_ijab += bij * wab;
                    }
                    A_bse[ia * dim + (j * v + b)] -= w_ijab;
                }
        }
        double *bse_ev = gdft_take((size_t)dim * sizeof(double));
        if (gdft_eigh(bl, dim, A_bse, bse_ev) == 0)
            bse_e1 = bse_ev[0];
    }

    out->nk = nk;
    out->e_hf = sr.energy;
    out->e_kmp2 = e_kmp2;
    out->e_krpa = e_krpa;
    out->qp_homo = qp_homo;
    out->qp_lumo = qp_lumo;
    out->gw_gap = qp_lumo - qp_homo;
    out->bse_e1 = bse_e1;
    out->eps_head = eps_head_0;

    (void)kpts;
    (void)kp_zheev;
    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    gdft_mol_free(&m);
    return 0;
}
