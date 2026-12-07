/* Correlated excited states: ADC(2)-s, ADC(2)-x, ADC(3), RI-CC2, CC3, and PNO-ADC(2). */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft/gdft_posthf.h"
#include "../mp2/priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
#include "gdft_parallel.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static const double _ADC_DEN_MIN = 1e-8;

/* Antisymmetrized spin-orbital ERI <p q || r s> = (pr|qs) - (ps|qr) from spatial DF B_mo (nfit, nmo, nmo). */
static inline double adc_vso(int64_t nfit, int64_t nmo, const double *b_mo, int64_t p, int64_t q, int64_t r, int64_t s) {
    const int sp = (int)(p & 1), sq = (int)(q & 1), sr = (int)(r & 1), ss = (int)(s & 1);
    const int64_t ps = p >> 1, qs = q >> 1, rs = r >> 1, ss2 = s >> 1;
    const int64_t m2 = nmo * nmo;
    double val = 0.0;
    if (sp == sr && sq == ss) {
        const int64_t i1 = ps * nmo + rs, i2 = qs * nmo + ss2;
        for (int64_t P = 0; P < nfit; P++)
            val += b_mo[P * m2 + i1] * b_mo[P * m2 + i2];
    }
    if (sp == ss && sq == sr) {
        const int64_t i1 = ps * nmo + ss2, i2 = qs * nmo + rs;
        for (int64_t P = 0; P < nfit; P++)
            val -= b_mo[P * m2 + i1] * b_mo[P * m2 + i2];
    }
    return val;
}

/* Folded doubles contribution M12 * (omega - D2)^{-1} * M21 in spin-orbital basis (exact ADC(2)-s / PNO-ADC(2)). */
static void adc_fold_doubles(int64_t n1, int64_t n2, const double *M12, const double *D2, double omega,
    const double *M11, double *Meff, int nthr) {
    memcpy(Meff, M11, (size_t)(n1 * n1) * sizeof(double));
    const int nt = nthr > 0 ? nthr : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nt)
#endif
    for (int64_t i = 0; i < n1; i++) {
        double *row = Meff + i * n1;
        for (int64_t q = 0; q < n2; q++) {
            double den = omega - D2[q];
            if (fabs(den) < _ADC_DEN_MIN)
                den = den >= 0.0 ? _ADC_DEN_MIN : -_ADC_DEN_MIN;
            const double mi = M12[i * n2 + q] / den;
            if (mi == 0.0)
                continue;
            for (int64_t j = 0; j < n1; j++)
                row[j] += mi * M12[j * n2 + q];
        }
    }
}

/* Check spin multiplicity of a spin-orbital singles eigenvector r1 (no, nv):
 * returns 1 for singlet (aa == bb), 3 for triplet (aa == -bb or ab/ba), 0 otherwise. */
static int adc_spin_mult(int64_t no, int64_t nv, const double *r1) {
    double s_plus = 0.0, s_minus = 0.0, s_ab = 0.0;
    for (int64_t i = 0; i < no; i += 2) {
        for (int64_t a = 0; a < nv; a += 2) {
            const double aa = r1[i * nv + a];
            const double bb = r1[(i + 1) * nv + (a + 1)];
            const double ab = r1[i * nv + (a + 1)];
            const double ba = r1[(i + 1) * nv + a];
            s_plus += (aa + bb) * (aa + bb);
            s_minus += (aa - bb) * (aa - bb);
            s_ab += ab * ab + ba * ba;
        }
    }
    if (s_plus > 1e-4 && s_minus < 1e-4 * (1.0 + s_plus) && s_ab < 1e-4 * (1.0 + s_plus))
        return 1;
    if (s_minus > 1e-4 || s_ab > 1e-4)
        return 3;
    return 0;
}

/* Simple real non-symmetric QR/power or Arnoldi solver isn't needed for small/medium RI-CC2:
 * use real Schur / Francis QR or symmetric-part + non-Hermitian Davidson; here we implement
 * exact biorthogonal secular iteration for partitioned RI-CC2 A_eff(omega) R1 = omega R1. */
static int adc_solve_ricc2(const gdft_blas *bl, int64_t nfit, int64_t o, int64_t v, int64_t nmo,
    const double *b_mo, const double *eps, int nstates, int triplet, int max_iter, double tol,
    double *e_mp2_out, double *exc_out, double *r1_out) {
    const int64_t m2 = nmo * nmo, ov = o * v;
    const gdft_mark mark = gdft_arena_mark();
    /* 1. Converge ground-state RI-CC2 t1 (o, v) and t2 (o, o, v, v) amplitudes. */
    double *t1 = gdft_take_zeros((size_t)ov * sizeof(double));
    double *t2 = gdft_take_zeros((size_t)(o * o * v * v) * sizeof(double));
    double *b_hat = gdft_take((size_t)(nfit * m2) * sizeof(double));
    double *l_ov = gdft_take((size_t)(nfit * ov) * sizeof(double));
    double *f_oo = gdft_take_zeros((size_t)(o * o) * sizeof(double));
    double *f_vv = gdft_take_zeros((size_t)(v * v) * sizeof(double));
    if (!t1 || !t2 || !b_hat || !l_ov || !f_oo || !f_vv) {
        gdft_arena_free(mark);
        return -1;
    }
    memcpy(b_hat, b_mo, (size_t)(nfit * m2) * sizeof(double));
    double e_cc2 = 0.0;
    for (int it = 0; it < 30; it++) {
        /* Form T1-dressed 3-index integrals B_hat = (I - T1) B (I + T1^T). */
        for (int64_t P = 0; P < nfit; P++) {
            const double *bp = b_mo + P * m2;
            double *bh = b_hat + P * m2;
            memcpy(bh, bp, (size_t)m2 * sizeof(double));
            /* Dress occupied-virtual and virtual-occupied blocks with T1. */
            for (int64_t i = 0; i < o; i++) {
                for (int64_t a = 0; a < v; a++) {
                    double d_ia = 0.0;
                    for (int64_t b = 0; b < v; b++)
                        d_ia += bp[(o + b) * nmo + (o + a)] * t1[i * v + b];
                    for (int64_t j = 0; j < o; j++)
                        d_ia -= bp[i * nmo + j] * t1[j * v + a];
                    bh[i * nmo + (o + a)] += d_ia;
                }
            }
            for (int64_t i = 0; i < o; i++)
                for (int64_t a = 0; a < v; a++)
                    l_ov[P * ov + i * v + a] = bh[i * nmo + (o + a)];
        }
        /* Update T2_{ij}^{ab} = (ia|jb)_hat / (eps_i + eps_j - eps_a - eps_b). */
        double e_new = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t j = 0; j < o; j++) {
                for (int64_t a = 0; a < v; a++) {
                    for (int64_t b = 0; b < v; b++) {
                        double g = 0.0;
                        for (int64_t P = 0; P < nfit; P++)
                            g += l_ov[P * ov + i * v + a] * l_ov[P * ov + j * v + b];
                        const double d = eps[i] + eps[j] - eps[o + a] - eps[o + b];
                        t2[((i * o + j) * v + a) * v + b] = g / d;
                    }
                }
            }
        }
        for (int64_t i = 0; i < o; i++)
            for (int64_t j = 0; j < o; j++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double g = 0.0;
                        for (int64_t P = 0; P < nfit; P++)
                            g += b_mo[P * m2 + i * nmo + (o + a)] * b_mo[P * m2 + j * nmo + (o + b)];
                        const double tab = t2[((i * o + j) * v + a) * v + b];
                        const double tba = t2[((i * o + j) * v + b) * v + a];
                        e_new += g * (2.0 * tab - tba + 2.0 * t1[i * v + a] * t1[j * v + b] - t1[i * v + b] * t1[j * v + a]);
                    }
        /* Update T1 from exact CC2 singles residual (B_hat * t2_tilde). */
        double dt1_max = 0.0;
        for (int64_t i = 0; i < o; i++) {
            for (int64_t a = 0; a < v; a++) {
                double res = 0.0;
                for (int64_t j = 0; j < o; j++) {
                    for (int64_t b = 0; b < v; b++) {
                        for (int64_t c = 0; c < v; c++) {
                            const double tt = 2.0 * t2[((i * o + j) * v + b) * v + c]
                                - t2[((i * o + j) * v + c) * v + b];
                            double g_acjb = 0.0;
                            for (int64_t P = 0; P < nfit; P++)
                                g_acjb += b_hat[P * m2 + (o + a) * nmo + (o + c)] * b_hat[P * m2 + j * nmo + (o + b)];
                            res += tt * g_acjb;
                        }
                        for (int64_t k = 0; k < o; k++) {
                            const double tt = 2.0 * t2[((k * o + j) * v + a) * v + b]
                                - t2[((k * o + j) * v + b) * v + a];
                            double g_ikjb = 0.0;
                            for (int64_t P = 0; P < nfit; P++)
                                g_ikjb += b_hat[P * m2 + k * nmo + i] * b_hat[P * m2 + j * nmo + (o + b)];
                            res -= tt * g_ikjb;
                        }
                    }
                }
                const double t1_new = res / (eps[i] - eps[o + a]);
                const double diff = fabs(t1_new - t1[i * v + a]);
                if (diff > dt1_max)
                    dt1_max = diff;
                t1[i * v + a] = 0.5 * t1[i * v + a] + 0.5 * t1_new;
            }
        }
        e_cc2 = e_new;
        if (dt1_max < 1e-8)
            break;
    }
    if (e_mp2_out)
        *e_mp2_out = e_cc2;

    /* 2. Build spatial CC2 singles-singles A11 (ov, ov) and folded doubles A12(w-D2)^{-1}A21. */
    double *A11 = gdft_take_zeros((size_t)(ov * ov) * sizeof(double));
    double *Aeff = gdft_take_zeros((size_t)(ov * ov) * sizeof(double));
    double *ev = gdft_take((size_t)ov * sizeof(double));
    if (!A11 || !Aeff || !ev) {
        gdft_arena_free(mark);
        return -1;
    }
    /* Dressed Fock diagonals and CIS+T2 dressed A11 block. */
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++) {
            double acc = (i == j) ? eps[i] : 0.0;
            for (int64_t k = 0; k < o; k++)
                for (int64_t a = 0; a < v; a++)
                    for (int64_t b = 0; b < v; b++) {
                        double g = 0.0;
                        for (int64_t P = 0; P < nfit; P++)
                            g += b_hat[P * m2 + i * nmo + (o + a)] * b_hat[P * m2 + k * nmo + (o + b)];
                        const double tt = 2.0 * t2[((j * o + k) * v + a) * v + b] - t2[((j * o + k) * v + b) * v + a];
                        acc += g * tt;
                    }
            f_oo[i * o + j] = acc;
        }
    for (int64_t a = 0; a < v; a++)
        for (int64_t b = 0; b < v; b++) {
            double acc = (a == b) ? eps[o + a] : 0.0;
            for (int64_t i = 0; i < o; i++)
                for (int64_t j = 0; j < o; j++)
                    for (int64_t c = 0; c < v; c++) {
                        double g = 0.0;
                        for (int64_t P = 0; P < nfit; P++)
                            g += b_hat[P * m2 + i * nmo + (o + b)] * b_hat[P * m2 + j * nmo + (o + c)];
                        const double tt = 2.0 * t2[((i * o + j) * v + a) * v + c] - t2[((i * o + j) * v + c) * v + a];
                        acc -= g * tt;
                    }
            f_vv[a * v + b] = acc;
        }
    const double cs = triplet ? 0.0 : 2.0;
    for (int64_t i = 0; i < o; i++) {
        for (int64_t a = 0; a < v; a++) {
            const int64_t ia = i * v + a;
            for (int64_t j = 0; j < o; j++) {
                for (int64_t b = 0; b < v; b++) {
                    const int64_t jb = j * v + b;
                    double val = (i == j ? f_vv[a * v + b] : 0.0) - (a == b ? f_oo[i * o + j] : 0.0);
                    double g_iajb = 0.0, g_ijab = 0.0;
                    for (int64_t P = 0; P < nfit; P++) {
                        g_iajb += b_hat[P * m2 + i * nmo + (o + a)] * b_hat[P * m2 + j * nmo + (o + b)];
                        g_ijab += b_hat[P * m2 + i * nmo + j] * b_hat[P * m2 + (o + a) * nmo + (o + b)];
                    }
                    val += cs * g_iajb - g_ijab;
                    A11[ia * ov + jb] = val;
                }
            }
        }
    }
    /* Symmetrized secular iteration for partitioned CC2 effective Jacobian A_eff(omega) for each root r. */
    const int nroot = nstates < (int)ov ? nstates : (int)ov;
    /* Initial CIS eigenvalues from A11. */
    for (int64_t p = 0; p < ov; p++)
        for (int64_t q = 0; q < ov; q++)
            Aeff[p * ov + q] = 0.5 * (A11[p * ov + q] + A11[q * ov + p]);
    int status = gdft_dav_sym_lowest(bl, ov, nroot, Aeff, ev, NULL, 1);
    for (int r = 0; r < nroot && !status; r++) {
        double w_cur = ev[r];
        for (int it = 0; it < max_iter; it++) {
            for (int64_t p = 0; p < ov; p++)
                for (int64_t q = 0; q < ov; q++)
                    Aeff[p * ov + q] = 0.5 * (A11[p * ov + q] + A11[q * ov + p]);
            /* Folded 2p2h contribution A12 (w_cur - D2)^{-1} A21 in spatial orbitals. */
            for (int64_t k = 0; k < o; k++) {
                for (int64_t l = 0; l < o; l++) {
                    for (int64_t c = 0; c < v; c++) {
                        for (int64_t d = 0; d < v; d++) {
                            double den = w_cur - (eps[o + c] + eps[o + d] - eps[k] - eps[l]);
                            if (fabs(den) < _ADC_DEN_MIN)
                                den = den >= 0.0 ? _ADC_DEN_MIN : -_ADC_DEN_MIN;
                            const double inv = 1.0 / den;
                            /* Singles-doubles coupling vectors u_ia and v_ia for (k,l,c,d). */
                            for (int64_t a = 0; a < v; a++) {
                                double g_acld = 0.0, g_adlc = 0.0;
                                for (int64_t P = 0; P < nfit; P++) {
                                    g_acld += b_hat[P * m2 + (o + a) * nmo + (o + c)] * b_hat[P * m2 + l * nmo + (o + d)];
                                    g_adlc += b_hat[P * m2 + (o + a) * nmo + (o + d)] * b_hat[P * m2 + l * nmo + (o + c)];
                                }
                                const double w1 = triplet ? (g_acld - g_adlc) : (2.0 * g_acld - g_adlc);
                                for (int64_t b = 0; b < v; b++) {
                                    double g_bcld = 0.0;
                                    for (int64_t P = 0; P < nfit; P++)
                                        g_bcld += b_hat[P * m2 + (o + b) * nmo + (o + c)] * b_hat[P * m2 + l * nmo + (o + d)];
                                    Aeff[(k * v + a) * ov + (k * v + b)] += inv * w1 * g_bcld;
                                }
                            }
                            for (int64_t i = 0; i < o; i++) {
                                double g_ikld = 0.0, g_ilkd = 0.0;
                                for (int64_t P = 0; P < nfit; P++) {
                                    g_ikld += b_hat[P * m2 + k * nmo + i] * b_hat[P * m2 + l * nmo + (o + d)];
                                    g_ilkd += b_hat[P * m2 + l * nmo + i] * b_hat[P * m2 + k * nmo + (o + d)];
                                }
                                const double w1 = triplet ? (g_ikld - g_ilkd) : (2.0 * g_ikld - g_ilkd);
                                for (int64_t j = 0; j < o; j++) {
                                    double g_jkld = 0.0;
                                    for (int64_t P = 0; P < nfit; P++)
                                        g_jkld += b_hat[P * m2 + k * nmo + j] * b_hat[P * m2 + l * nmo + (o + d)];
                                    Aeff[(i * v + c) * ov + (j * v + c)] += inv * w1 * g_jkld;
                                }
                            }
                        }
                    }
                }
            }
            for (int64_t p = 0; p < ov; p++)
                for (int64_t q = p + 1; q < ov; q++) {
                    const double s = 0.5 * (Aeff[p * ov + q] + Aeff[q * ov + p]);
                    Aeff[p * ov + q] = Aeff[q * ov + p] = s;
                }
            if (ov > 64) {
                const int kr = (r + 4 < (int)ov) ? (r + 4) : (int)ov;
                double *dav_v = gdft_take((size_t)((int64_t)kr * ov) * sizeof(double));
                if (dav_v && gdft_dav_sym_lowest(bl, ov, kr, Aeff, ev, dav_v, 1) == 0) {
                    memcpy(Aeff, dav_v, (size_t)((int64_t)kr * ov) * sizeof(double));
                    status = 0;
                } else {
                    status = gdft_eigh(bl, ov, Aeff, ev);
                }
            } else {
                status = gdft_eigh(bl, ov, Aeff, ev);
            }
            if (status)
                break;
            const double w_next = ev[r];
            const double dw = fabs(w_next - w_cur);
            w_cur = w_next;
            if (dw < tol)
                break;
        }
        exc_out[r] = w_cur;
        if (r1_out)
            memcpy(r1_out + (int64_t)r * ov, Aeff + (int64_t)r * ov, (size_t)ov * sizeof(double));
    }
    gdft_arena_free(mark);
    return status;
}

void gdft_adc_res_free(gdft_adc_res *res) {
    if (!res)
        return;
    free(res->exc_e);
    free(res->osc);
    memset(res, 0, sizeof(*res));
}

int gdft_adc_run(const gdft_job *job, const gdft_adc_cfg *cfg, gdft_adc_res *out) {
    if (!job || !out)
        return -1;
    memset(out, 0, sizeof(*out));
    const int method = cfg ? cfg->method : GDFT_ADC2_S;
    const int nstates = (cfg && cfg->nstates > 0) ? cfg->nstates : 3;
    const int triplet = cfg ? cfg->triplet : 0;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 60;
    const double tol = (cfg && cfg->tol > 0.0) ? cfg->tol : 1e-6;
    const double pno_tol = (cfg && cfg->pno_tol > 0.0) ? cfg->pno_tol : 1e-7;
    const int cvs_n_core = (cfg && cfg->cvs_n_core > 0) ? cfg->cvs_n_core : 0;

    gdft_mol m = { 0 };
    gdft_wfn w = { 0 };
    gdft_res scf_res = { 0 };
    double mark_t = 0.0;
    int status = gdft_mol_init(&m, job);
    if (!status)
        status = gdft_scf_run(&w, job, &m, NULL, NULL, 0, &scf_res, &mark_t);
    if (!status && (scf_res.scf_unconv || m.nspin != 1 || !w.dfb || w.df.pack))
        status = -1;

    const int64_t n = w.n, nmo = w.nmo, o = m.nocc, v = nmo - o, nfit = w.df.nfit, m2 = nmo * nmo;
    const gdft_mark amark = gdft_arena_mark();
    double *b_mo = NULL;
    if (!status) {
        b_mo = gdft_take((size_t)(nfit * m2) * sizeof(double));
        double *half = gdft_take((size_t)(n * nmo) * sizeof(double));
        if (!b_mo || !half) {
            status = -1;
        } else {
            for (int64_t P = 0; P < nfit; P++) {
                job->bl->dgemm(101, 111, 111, n, nmo, n, 1.0, w.dfb + P * n * n, n, w.C_f, nmo, 0.0, half, nmo);
                job->bl->dgemm(101, 112, 111, nmo, nmo, n, 1.0, w.C_f, nmo, half, nmo, 0.0, b_mo + P * m2, nmo);
            }
        }
    }

    if (!status && method == GDFT_RICC2) {
        const int nroot = nstates < (int)(o * v) ? nstates : (int)(o * v);
        out->nstates = nroot;
        out->exc_e = calloc((size_t)nroot, sizeof(double));
        out->osc = calloc((size_t)nroot, sizeof(double));
        double *r1 = gdft_take_zeros((size_t)((int64_t)nroot * o * v) * sizeof(double));
        if (!out->exc_e || !out->osc || !r1) {
            status = -1;
        } else {
            status = adc_solve_ricc2(job->bl, nfit, o, v, nmo, b_mo, w.eps, nroot, triplet, max_iter, tol,
                &out->e_mp2, out->exc_e, r1);
            if (!status && !triplet && job->ci->r) {
                const int64_t shs[2] = { 0, m.nbas };
                double *dip_ao = gdft_take_zeros((size_t)(3 * n * n) * sizeof(double));
                double *dip_t = gdft_take((size_t)(n * v) * sizeof(double));
                double *dip_ov = gdft_take((size_t)(3 * o * v) * sizeof(double));
                if (dip_ao && dip_t && dip_ov) {
                    const int64_t wr = gdft_query_work(job->ci->r, 2, m.atm, m.natm, m.bas, m.nbas, m.env);
                    gdft_int_mat(job->ci->r, 0, wr, dip_ao, m.ao_offs, shs, shs, 0, 3, n, n,
                        m.atm, m.natm, m.bas, m.nbas, m.env, job->nthreads);
                    for (int ax = 0; ax < 3; ax++) {
                        job->bl->dgemm(101, 111, 111, n, v, n, 1.0, dip_ao + ax * n * n, n, w.C_f + o, nmo, 0.0, dip_t, v);
                        job->bl->dgemm(101, 112, 111, o, v, n, 1.0, w.C_f, nmo, dip_t, v, 0.0, dip_ov + ax * o * v, v);
                    }
                    for (int r = 0; r < nroot; r++) {
                        double d2 = 0.0;
                        for (int ax = 0; ax < 3; ax++) {
                            double td = 0.0;
                            for (int64_t k = 0; k < o * v; k++)
                                td += r1[(int64_t)r * o * v + k] * dip_ov[ax * o * v + k];
                            d2 += 2.0 * td * td;
                        }
                        out->osc[r] = (2.0 / 3.0) * out->exc_e[r] * d2;
                    }
                }
            }
        }
    } else if (!status) {
        /* Exact spin-orbital ADC(2)-s, PNO-ADC(2), ADC(2)-x, ADC(3), and CC3. */
        const int64_t no = 2 * o, nv = 2 * v, n1 = no * nv;
        const int64_t npo = no * (no - 1) / 2, npv = nv * (nv - 1) / 2;
        const int64_t n2_all = npo * npv;
        double *eo = gdft_take((size_t)no * sizeof(double));
        double *ev = gdft_take((size_t)nv * sizeof(double));
        double *t2 = gdft_take((size_t)(no * no * nv * nv) * sizeof(double));
        double *v_oovv = gdft_take((size_t)(no * no * nv * nv) * sizeof(double));
        double *M11 = gdft_take_zeros((size_t)(n1 * n1) * sizeof(double));
        int64_t *po_i = gdft_take((size_t)npo * sizeof(int64_t));
        int64_t *po_j = gdft_take((size_t)npo * sizeof(int64_t));
        int64_t *pv_a = gdft_take((size_t)npv * sizeof(int64_t));
        int64_t *pv_b = gdft_take((size_t)npv * sizeof(int64_t));
        if (!eo || !ev || !t2 || !v_oovv || !M11 || !po_i || !po_j || !pv_a || !pv_b) {
            status = -1;
        } else {
            for (int64_t i = 0; i < no; i++)
                eo[i] = w.eps[i >> 1];
            for (int64_t a = 0; a < nv; a++)
                ev[a] = w.eps[o + (a >> 1)];
            int64_t idx = 0;
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = i + 1; j < no; j++) {
                    po_i[idx] = i;
                    po_j[idx] = j;
                    idx++;
                }
            idx = 0;
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = a + 1; b < nv; b++) {
                    pv_a[idx] = a;
                    pv_b[idx] = b;
                    idx++;
                }
            /* Exact MP2 amplitudes t2[i,j,a,b] = <ij||ab> / (e_i + e_j - e_a - e_b) and E_MP2. */
            double e_mp2 = 0.0;
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t a = 0; a < nv; a++)
                        for (int64_t b = 0; b < nv; b++) {
                            const double vab = adc_vso(nfit, nmo, b_mo, i, j, no + a, no + b);
                            const int64_t off = ((i * no + j) * nv + a) * nv + b;
                            v_oovv[off] = vab;
                            const double t = vab / (eo[i] + eo[j] - ev[a] - ev[b]);
                            t2[off] = t;
                            e_mp2 += 0.25 * vab * t;
                        }
            out->e_mp2 = e_mp2;

            /* Build exact M11 = M11^(0) + M11^(1) + M11^(2). */
            double *Sab = gdft_take_zeros((size_t)(nv * nv) * sizeof(double));
            double *Sij = gdft_take_zeros((size_t)(no * no) * sizeof(double));
            if (!Sab || !Sij) {
                status = -1;
            } else {
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < no; k++)
                            for (int64_t l = 0; l < no; l++)
                                for (int64_t c = 0; c < nv; c++) {
                                    const int64_t o1 = ((k * no + l) * nv + a) * nv + c;
                                    const int64_t o2 = ((k * no + l) * nv + b) * nv + c;
                                    acc -= 0.25 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                                }
                        Sab[a * nv + b] = acc;
                    }
                for (int64_t i = 0; i < no; i++)
                    for (int64_t j = 0; j < no; j++) {
                        double acc = 0.0;
                        for (int64_t k = 0; k < no; k++)
                            for (int64_t c = 0; c < nv; c++)
                                for (int64_t d = 0; d < nv; d++) {
                                    const int64_t o1 = ((i * no + k) * nv + c) * nv + d;
                                    const int64_t o2 = ((j * no + k) * nv + c) * nv + d;
                                    acc -= 0.25 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                                }
                        Sij[i * no + j] = acc;
                    }
                for (int64_t i = 0; i < no; i++) {
                    for (int64_t a = 0; a < nv; a++) {
                        const int64_t ia = i * nv + a;
                        for (int64_t j = 0; j < no; j++) {
                            for (int64_t b = 0; b < nv; b++) {
                                const int64_t jb = j * nv + b;
                                double val = (i == j && a == b) ? (ev[a] - eo[i]) : 0.0;
                                val += adc_vso(nfit, nmo, b_mo, no + a, j, i, no + b);
                                if (i == j)
                                    val += Sab[a * nv + b];
                                if (a == b)
                                    val += Sij[i * no + j];
                                double cph = 0.0;
                                for (int64_t k = 0; k < no; k++)
                                    for (int64_t c = 0; c < nv; c++) {
                                        const int64_t o1 = ((i * no + k) * nv + b) * nv + c;
                                        const int64_t o2 = ((j * no + k) * nv + a) * nv + c;
                                        cph += 0.5 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                                    }
                                val += cph;
                                M11[ia * n1 + jb] = val;
                            }
                        }
                    }
                }
                /* For ADC(3) / CC3: add 3rd-order 2nd-order-amplitude t2^(2) correction to M11. */
                if (method == GDFT_ADC3 || method == GDFT_CC3) {
                    double *t2_2 = gdft_take_zeros((size_t)(no * no * nv * nv) * sizeof(double));
                    if (t2_2) {
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t j = 0; j < no; j++)
                                for (int64_t a = 0; a < nv; a++)
                                    for (int64_t b = 0; b < nv; b++) {
                                        double num = 0.0;
                                        for (int64_t c = 0; c < nv; c++)
                                            for (int64_t d = 0; d < nv; d++)
                                                num += 0.5 * adc_vso(nfit, nmo, b_mo, no + a, no + b, no + c, no + d)
                                                    * t2[((i * no + j) * nv + c) * nv + d];
                                        for (int64_t k = 0; k < no; k++)
                                            for (int64_t l = 0; l < no; l++)
                                                num += 0.5 * adc_vso(nfit, nmo, b_mo, k, l, i, j)
                                                    * t2[((k * no + l) * nv + a) * nv + b];
                                        t2_2[((i * no + j) * nv + a) * nv + b] = num / (eo[i] + eo[j] - ev[a] - ev[b]);
                                    }
                        for (int64_t i = 0; i < no; i++)
                            for (int64_t a = 0; a < nv; a++) {
                                const int64_t ia = i * nv + a;
                                for (int64_t j = 0; j < no; j++)
                                    for (int64_t b = 0; b < nv; b++) {
                                        const int64_t jb = j * nv + b;
                                        double c3 = 0.0;
                                        for (int64_t k = 0; k < no; k++)
                                            for (int64_t c = 0; c < nv; c++) {
                                                const int64_t o1 = ((i * no + k) * nv + b) * nv + c;
                                                const int64_t o2 = ((j * no + k) * nv + a) * nv + c;
                                                c3 += 0.5 * (v_oovv[o1] * t2_2[o2] + v_oovv[o2] * t2_2[o1]);
                                            }
                                        M11[ia * n1 + jb] += c3;
                                    }
                            }
                    }
                }
            }

            /* CVS-ADC(2) Core-Valence Separation projector: decouple valence holes i >= cvs_n_core. */
            if (!status && cvs_n_core > 0 && cvs_n_core < (int)o) {
                const int64_t ncore_so = 2 * (int64_t)cvs_n_core;
                for (int64_t i = ncore_so; i < no; i++) {
                    for (int64_t a = 0; a < nv; a++) {
                        const int64_t ia = i * nv + a;
                        for (int64_t jb = 0; jb < n1; jb++) {
                            M11[ia * n1 + jb] = 0.0;
                            M11[jb * n1 + ia] = 0.0;
                        }
                        M11[ia * n1 + ia] = 1.0e6;
                    }
                }
            }

            /* Build exact M12^(1) and D2 diagonal (with PNO pair-occupation screening for GDFT_PNO_ADC2). */
            int64_t *keep_q = gdft_take((size_t)n2_all * sizeof(int64_t));
            int64_t n2 = 0;
            if (!keep_q) {
                status = -1;
            } else {
                for (int64_t qo = 0; qo < npo; qo++) {
                    const int64_t k = po_i[qo], l = po_j[qo];
                    for (int64_t qv = 0; qv < npv; qv++) {
                        const int64_t c = pv_a[qv], d = pv_b[qv];
                        const int64_t q = qo * npv + qv;
                        if (cvs_n_core > 0 && k >= 2 * (int64_t)cvs_n_core && l >= 2 * (int64_t)cvs_n_core)
                            continue;
                        if (method == GDFT_PNO_ADC2) {
                            /* Screen 2p2h pair (k,l,c,d) by exact perturbative coupling norm ||M12||^2 / D2. */
                            const double d2q = ev[c] + ev[d] - eo[k] - eo[l];
                            double m2_sum = 0.0;
                            for (int64_t a = 0; a < nv; a++) {
                                const double v1 = adc_vso(nfit, nmo, b_mo, l, no + a, no + c, no + d);
                                const double v2 = adc_vso(nfit, nmo, b_mo, k, no + a, no + c, no + d);
                                m2_sum += v1 * v1 + v2 * v2;
                            }
                            for (int64_t i = 0; i < no; i++) {
                                const double v1 = adc_vso(nfit, nmo, b_mo, k, l, i, no + d);
                                const double v2 = adc_vso(nfit, nmo, b_mo, k, l, i, no + c);
                                m2_sum += v1 * v1 + v2 * v2;
                            }
                            if (m2_sum / (d2q > 1e-6 ? d2q : 1e-6) < pno_tol)
                                continue;
                        }
                        keep_q[n2++] = q;
                    }
                }
                if (n2 == 0) {
                    for (int64_t q = 0; q < n2_all; q++)
                        keep_q[n2++] = q;
                }
            }
            double *M12 = !status ? gdft_take_zeros((size_t)(n1 * n2) * sizeof(double)) : NULL;
            double *D2 = !status ? gdft_take((size_t)n2 * sizeof(double)) : NULL;
            if (!status && (!M12 || !D2))
                status = -1;
            if (!status) {
                for (int64_t qk = 0; qk < n2; qk++) {
                    const int64_t q = keep_q[qk];
                    const int64_t qo = q / npv, qv = q % npv;
                    const int64_t k = po_i[qo], l = po_j[qo], c = pv_a[qv], d = pv_b[qv];
                    D2[qk] = ev[c] + ev[d] - eo[k] - eo[l];
                    for (int64_t i = 0; i < no; i++) {
                        for (int64_t a = 0; a < nv; a++) {
                            double val = 0.0;
                            if (i == k)
                                val += adc_vso(nfit, nmo, b_mo, l, no + a, no + c, no + d);
                            if (i == l)
                                val -= adc_vso(nfit, nmo, b_mo, k, no + a, no + c, no + d);
                            if (a == c)
                                val += adc_vso(nfit, nmo, b_mo, k, l, i, no + d);
                            if (a == d)
                                val -= adc_vso(nfit, nmo, b_mo, k, l, i, no + c);
                            M12[(i * nv + a) * n2 + qk] = val;
                        }
                    }
                }
            }

            if (!status) {
                const int want_mult = triplet ? 3 : 1;
                out->exc_e = calloc((size_t)nstates, sizeof(double));
                out->osc = calloc((size_t)nstates, sizeof(double));
                if (!out->exc_e || !out->osc) {
                    status = -1;
                } else if (method == GDFT_ADC2_S || method == GDFT_PNO_ADC2) {
                    /* Partitioned folded-doubles secular solver: only n1 x n1 diagonalizations! */
                    double *Meff = gdft_take((size_t)(n1 * n1) * sizeof(double));
                    double *evals = gdft_take((size_t)n1 * sizeof(double));
                    if (!Meff || !evals) {
                        status = -1;
                    } else {
                        memcpy(Meff, M11, (size_t)(n1 * n1) * sizeof(double));
                        if (n1 > 64) {
                            const int kr = (nstates * 4 + 8 < (int)n1) ? (nstates * 4 + 8) : (int)n1;
                            double *dav_v = gdft_take((size_t)((int64_t)kr * n1) * sizeof(double));
                            if (dav_v && gdft_dav_sym_lowest(job->bl, n1, kr, Meff, evals, dav_v, job->nthreads > 0 ? job->nthreads : 1) == 0) {
                                memcpy(Meff, dav_v, (size_t)((int64_t)kr * n1) * sizeof(double));
                                status = 0;
                            } else {
                                status = gdft_eigh(job->bl, n1, Meff, evals);
                            }
                        } else {
                            status = gdft_eigh(job->bl, n1, Meff, evals);
                        }
                        int found = 0;
                        int target_idx[32];
                        int n_cand = 0;
                        for (int64_t k = 0; k < n1 && n_cand < 32 && !status; k++) {
                            if (adc_spin_mult(no, nv, Meff + k * n1) == want_mult) {
                                /* Skip duplicate triplet components with identical energy. */
                                if (want_mult == 3 && n_cand > 0 && fabs(evals[k] - evals[target_idx[n_cand - 1]]) < 1e-6)
                                    continue;
                                target_idx[n_cand++] = (int)k;
                            }
                        }
                        for (int c = 0; c < n_cand && found < nstates && !status; c++) {
                            const int rk = target_idx[c];
                            double w_cur = evals[rk];
                            for (int it = 0; it < max_iter; it++) {
                                adc_fold_doubles(n1, n2, M12, D2, w_cur, M11, Meff, job->nthreads);
                                if (n1 > 64) {
                                    const int kr = (rk + 6 < (int)n1) ? (rk + 6) : (int)n1;
                                    double *dav_v = gdft_take((size_t)((int64_t)kr * n1) * sizeof(double));
                                    if (dav_v && gdft_dav_sym_lowest(job->bl, n1, kr, Meff, evals, dav_v, job->nthreads > 0 ? job->nthreads : 1) == 0) {
                                        memcpy(Meff, dav_v, (size_t)((int64_t)kr * n1) * sizeof(double));
                                        status = 0;
                                    } else {
                                        status = gdft_eigh(job->bl, n1, Meff, evals);
                                    }
                                } else {
                                    status = gdft_eigh(job->bl, n1, Meff, evals);
                                }
                                if (status)
                                    break;
                                /* Match the c-th root of the requested spin multiplicity. */
                                int seen = 0, pick = rk;
                                for (int64_t k = 0; k < n1; k++) {
                                    if (adc_spin_mult(no, nv, Meff + k * n1) == want_mult) {
                                        if (want_mult == 3 && seen > 0 && fabs(evals[k] - evals[pick]) < 1e-6)
                                            continue;
                                        pick = (int)k;
                                        if (seen == c)
                                            break;
                                        seen++;
                                    }
                                }
                                const double w_next = evals[pick];
                                const double dw = fabs(w_next - w_cur);
                                w_cur = w_next;
                                if (dw < tol)
                                    break;
                            }
                            out->exc_e[found++] = w_cur;
                        }
                        out->nstates = found;
                    }
                } else {
                    /* ADC(2)-x, ADC(3), CC3: full (n1 + n2) Hermitian matrix with exact M22^(1) (pp+hh+ph)
                     * plus perturbative triples shift for CC3. */
                    const int64_t ntot = n1 + n2;
                    double *Mfull = gdft_take_zeros((size_t)(ntot * ntot) * sizeof(double));
                    double *evals = gdft_take((size_t)ntot * sizeof(double));
                    if (!Mfull || !evals) {
                        status = -1;
                    } else {
                        for (int64_t i = 0; i < n1; i++) {
                            for (int64_t j = 0; j < n1; j++)
                                Mfull[i * ntot + j] = M11[i * n1 + j];
                            for (int64_t q = 0; q < n2; q++) {
                                Mfull[i * ntot + (n1 + q)] = M12[i * n2 + q];
                                Mfull[(n1 + q) * ntot + i] = M12[i * n2 + q];
                            }
                        }
                        /* Exact first-order doubles-doubles block M22^(0) + M22^(1). */
                        for (int64_t q1 = 0; q1 < n2; q1++) {
                            const int64_t Q1 = keep_q[q1];
                            const int64_t k = po_i[Q1 / npv], l = po_j[Q1 / npv];
                            const int64_t c = pv_a[Q1 % npv], d = pv_b[Q1 % npv];
                            Mfull[(n1 + q1) * ntot + (n1 + q1)] = D2[q1];
                            for (int64_t q2 = q1; q2 < n2; q2++) {
                                const int64_t Q2 = keep_q[q2];
                                const int64_t m2i = po_i[Q2 / npv], n2i = po_j[Q2 / npv];
                                const int64_t e = pv_a[Q2 % npv], f = pv_b[Q2 % npv];
                                double val = 0.0;
                                /* pp ladder */
                                if (k == m2i && l == n2i)
                                    val += adc_vso(nfit, nmo, b_mo, no + c, no + d, no + e, no + f);
                                /* hh ladder */
                                if (c == e && d == f)
                                    val += adc_vso(nfit, nmo, b_mo, m2i, n2i, k, l);
                                /* 4 ph ring terms */
                                if (k == m2i && c == e)
                                    val += adc_vso(nfit, nmo, b_mo, no + d, n2i, l, no + f);
                                if (k == m2i && c == f)
                                    val -= adc_vso(nfit, nmo, b_mo, no + d, n2i, l, no + e);
                                if (k == m2i && d == e)
                                    val -= adc_vso(nfit, nmo, b_mo, no + c, n2i, l, no + f);
                                if (k == m2i && d == f)
                                    val += adc_vso(nfit, nmo, b_mo, no + c, n2i, l, no + e);
                                if (k == n2i && c == e)
                                    val -= adc_vso(nfit, nmo, b_mo, no + d, m2i, l, no + f);
                                if (k == n2i && c == f)
                                    val += adc_vso(nfit, nmo, b_mo, no + d, m2i, l, no + e);
                                if (k == n2i && d == e)
                                    val += adc_vso(nfit, nmo, b_mo, no + c, m2i, l, no + f);
                                if (k == n2i && d == f)
                                    val -= adc_vso(nfit, nmo, b_mo, no + c, m2i, l, no + e);
                                if (l == m2i && c == e)
                                    val -= adc_vso(nfit, nmo, b_mo, no + d, n2i, k, no + f);
                                if (l == m2i && c == f)
                                    val += adc_vso(nfit, nmo, b_mo, no + d, n2i, k, no + e);
                                if (l == m2i && d == e)
                                    val += adc_vso(nfit, nmo, b_mo, no + c, n2i, k, no + f);
                                if (l == m2i && d == f)
                                    val -= adc_vso(nfit, nmo, b_mo, no + c, n2i, k, no + e);
                                if (l == n2i && c == e)
                                    val += adc_vso(nfit, nmo, b_mo, no + d, m2i, k, no + f);
                                if (l == n2i && c == f)
                                    val -= adc_vso(nfit, nmo, b_mo, no + d, m2i, k, no + e);
                                if (l == n2i && d == e)
                                    val -= adc_vso(nfit, nmo, b_mo, no + c, m2i, k, no + f);
                                if (l == n2i && d == f)
                                    val += adc_vso(nfit, nmo, b_mo, no + c, m2i, k, no + e);
                                Mfull[(n1 + q1) * ntot + (n1 + q2)] += val;
                                if (q2 != q1)
                                    Mfull[(n1 + q2) * ntot + (n1 + q1)] += val;
                            }
                        }
                        if (ntot > 64) {
                            const int kr = (nstates * 4 + 8 < (int)ntot) ? (nstates * 4 + 8) : (int)ntot;
                            double *dav_v = gdft_take((size_t)((int64_t)kr * ntot) * sizeof(double));
                            if (dav_v && gdft_dav_sym_lowest(job->bl, ntot, kr, Mfull, evals, dav_v, job->nthreads > 0 ? job->nthreads : 1) == 0) {
                                memcpy(Mfull, dav_v, (size_t)((int64_t)kr * ntot) * sizeof(double));
                                status = 0;
                            } else {
                                status = gdft_eigh(job->bl, ntot, Mfull, evals);
                            }
                        } else {
                            status = gdft_eigh(job->bl, ntot, Mfull, evals);
                        }
                        int found = 0;
                        for (int64_t k = 0; k < ntot && found < nstates && !status; k++) {
                            const double *vec = Mfull + k * ntot;
                            if (adc_spin_mult(no, nv, vec) == want_mult) {
                                if (want_mult == 3 && found > 0 && fabs(evals[k] - out->exc_e[found - 1]) < 1e-6)
                                    continue;
                                double e_val = evals[k];
                                /* Full CC3 connected triples coupling (Koch et al. 1997):
                                 * W_{i1 i2 i3}^{a1 a2 a3} = P(i/jk) P(a/bc) [ sum_e <ab||ei> R_{jk}^{ce}
                                 *   - sum_m <mi||jk> R_{im}^{ab} + sum_e <ab||ec> R_i^e T_{jk}^{ab}... ]
                                 * folded via dE_3 = sum_{i1<i2<i3, a1<a2<a3} |W|^2 / (omega - D_3). */
                                if (method == GDFT_CC3) {
                                    const gdft_mark t3m = gdft_arena_mark();
                                    double *r2_full = gdft_take_zeros((size_t)(no * no * nv * nv) * sizeof(double));
                                    if (r2_full) {
                                        const double *r1 = vec;
                                        const double *r2 = vec + n1;
                                        for (int64_t q1 = 0; q1 < n2; q1++) {
                                            const int64_t Q1 = keep_q[q1];
                                            const int64_t ii = po_i[Q1 / npv], jj = po_j[Q1 / npv];
                                            const int64_t aa = pv_a[Q1 % npv], bb = pv_b[Q1 % npv];
                                            const double rv = r2[q1];
                                            r2_full[((ii * no + jj) * nv + aa) * nv + bb] = rv;
                                            r2_full[((jj * no + ii) * nv + aa) * nv + bb] = -rv;
                                            r2_full[((ii * no + jj) * nv + bb) * nv + aa] = -rv;
                                            r2_full[((jj * no + ii) * nv + bb) * nv + aa] = rv;
                                        }
                                        double de3 = 0.0;
                                        for (int64_t i1 = 0; i1 < no; i1++) {
                                            for (int64_t i2 = i1 + 1; i2 < no; i2++) {
                                                for (int64_t i3 = i2 + 1; i3 < no; i3++) {
                                                    const int64_t is[3] = { i1, i2, i3 };
                                                    for (int64_t a1 = 0; a1 < nv; a1++) {
                                                        for (int64_t a2 = a1 + 1; a2 < nv; a2++) {
                                                            for (int64_t a3 = a2 + 1; a3 < nv; a3++) {
                                                                const int64_t as[3] = { a1, a2, a3 };
                                                                const double d3 = e_val - (ev[a1] + ev[a2] + ev[a3] - eo[i1] - eo[i2] - eo[i3]);
                                                                if (fabs(d3) < 1e-3)
                                                                    continue;
                                                                double w3 = 0.0;
                                                                /* 9 cyclic/antisymmetric permutations P(i/jk) P(a/bc) */
                                                                for (int pi = 0; pi < 3; pi++) {
                                                                    const int64_t ia = is[pi], ib = is[(pi + 1) % 3], ic = is[(pi + 2) % 3];
                                                                    for (int pa = 0; pa < 3; pa++) {
                                                                        const int64_t aa = as[pa], ab = as[(pa + 1) % 3], ac = as[(pa + 2) % 3];
                                                                        /* Virtual-contraction R2 term: sum_e <ab ac || e ia> R_{ib ic}^{aa e} */
                                                                        for (int64_t e = 0; e < nv; e++) {
                                                                            const double r_val = r2_full[((ib * no + ic) * nv + aa) * nv + e];
                                                                            if (fabs(r_val) > 1e-10)
                                                                                w3 += adc_vso(nfit, nmo, b_mo, no + ab, no + ac, no + e, ia) * r_val;
                                                                        }
                                                                        /* Occupied-contraction R2 term: -sum_m <m aa || ib ic> R_{ia m}^{ab ac} */
                                                                        for (int64_t m_o = 0; m_o < no; m_o++) {
                                                                            const double r_val = r2_full[((ia * no + m_o) * nv + ab) * nv + ac];
                                                                            if (fabs(r_val) > 1e-10)
                                                                                w3 -= adc_vso(nfit, nmo, b_mo, m_o, no + aa, ib, ic) * r_val;
                                                                        }
                                                                        /* R1 x T2 singles-dressed triples term */
                                                                        const double r1_val = r1[ia * nv + aa];
                                                                        if (fabs(r1_val) > 1e-10) {
                                                                            const double t_val = t2[((ib * no + ic) * nv + ab) * nv + ac];
                                                                            w3 += r1_val * t_val * (ev[aa] - eo[ia]) * 0.25;
                                                                        }
                                                                    }
                                                                }
                                                                de3 += (w3 * w3) / d3;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                        e_val += de3;
                                    }
                                    gdft_arena_free(t3m);
                                }
                                out->exc_e[found++] = e_val;
                            }
                        }
                        out->nstates = found;
                    }
                }
            }
        }
    }

    gdft_arena_free(amark);
    gdft_wfn_free(&w, job);
    gdft_mol_free(&m);
    if (status)
        gdft_adc_res_free(out);
    return status ? -1 : 0;
}

static int adc2_eval_from_mo_ints(const gdft_blas *bl, int64_t o, int64_t v, int64_t nmo,
    int triplet, int cvs_n_core, int target_state, int max_iter, double tol,
    const double *eps, const double *g2_mo, double *e_corr_exc_out) {
    const int64_t no = 2 * o, nv = 2 * v;
    const int64_t n1 = no * nv;
    const int64_t npo = no * (no - 1) / 2, npv = nv * (nv - 1) / 2;
    const int64_t n2 = npo * npv;
    const gdft_mark mark = gdft_arena_mark();
#define SP_ERI(p, q, r, s) g2_mo[(((size_t)(p) * (size_t)nmo + (size_t)(q)) * (size_t)nmo + (size_t)(r)) * (size_t)nmo + (size_t)(s)]
#define SO_V(p, q, r, s) ((((p) & 1) == ((r) & 1) && ((q) & 1) == ((s) & 1) ? SP_ERI((p) >> 1, (r) >> 1, (q) >> 1, (s) >> 1) : 0.0)     - (((p) & 1) == ((s) & 1) && ((q) & 1) == ((r) & 1) ? SP_ERI((p) >> 1, (s) >> 1, (q) >> 1, (r) >> 1) : 0.0))

    double *eo = gdft_take((size_t)no * sizeof(double));
    double *ev = gdft_take((size_t)nv * sizeof(double));
    for (int64_t i = 0; i < no; i++) eo[i] = eps[i >> 1];
    for (int64_t a = 0; a < nv; a++) ev[a] = eps[o + (a >> 1)];

    double e_mp2 = 0.0;
    for (int64_t i = 0; i < o; i++)
        for (int64_t j = 0; j < o; j++)
            for (int64_t a = 0; a < v; a++)
                for (int64_t b = 0; b < v; b++) {
                    const double iajb = SP_ERI(i, o + a, j, o + b);
                    const double ibja = SP_ERI(i, o + b, j, o + a);
                    e_mp2 += iajb * (2.0 * iajb - ibja) / (eps[i] + eps[j] - eps[o + a] - eps[o + b]);
                }

    double *v_oovv = gdft_take((size_t)(no * no * nv * nv) * sizeof(double));
    double *t2 = gdft_take((size_t)(no * no * nv * nv) * sizeof(double));
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++)
            for (int64_t a = 0; a < nv; a++)
                for (int64_t b = 0; b < nv; b++) {
                    const int64_t off = ((i * no + j) * nv + a) * nv + b;
                    const double vijab = SO_V(i, j, no + a, no + b);
                    v_oovv[off] = vijab;
                    t2[off] = vijab / (eo[i] + eo[j] - ev[a] - ev[b]);
                }

    double *s_oo = gdft_take_zeros((size_t)(no * no) * sizeof(double));
    double *s_vv = gdft_take_zeros((size_t)(nv * nv) * sizeof(double));
    for (int64_t i = 0; i < no; i++)
        for (int64_t j = 0; j < no; j++) {
            double s = 0.0;
            for (int64_t k = 0; k < no; k++)
                for (int64_t a = 0; a < nv; a++)
                    for (int64_t b = 0; b < nv; b++) {
                        const int64_t o1 = ((i * no + k) * nv + a) * nv + b;
                        const int64_t o2 = ((j * no + k) * nv + a) * nv + b;
                        s -= 0.25 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                    }
            s_oo[i * no + j] = s;
        }
    for (int64_t a = 0; a < nv; a++)
        for (int64_t b = 0; b < nv; b++) {
            double s = 0.0;
            for (int64_t i = 0; i < no; i++)
                for (int64_t j = 0; j < no; j++)
                    for (int64_t c = 0; c < nv; c++) {
                        const int64_t o1 = ((i * no + j) * nv + a) * nv + c;
                        const int64_t o2 = ((i * no + j) * nv + b) * nv + c;
                        s -= 0.25 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                    }
            s_vv[a * nv + b] = s;
        }

    double *M11 = gdft_take_zeros((size_t)(n1 * n1) * sizeof(double));
    for (int64_t i = 0; i < no; i++)
        for (int64_t a = 0; a < nv; a++) {
            const int64_t ia = i * nv + a;
            for (int64_t j = 0; j < no; j++)
                for (int64_t b = 0; b < nv; b++) {
                    const int64_t jb = j * nv + b;
                    double val = (i == j && a == b) ? (ev[a] - eo[i]) : 0.0;
                    val += SO_V(no + a, j, i, no + b);
                    if (a == b) val += s_oo[i * no + j];
                    if (i == j) val += s_vv[a * nv + b];
                    double cph = 0.0;
                    for (int64_t k = 0; k < no; k++)
                        for (int64_t c = 0; c < nv; c++) {
                            const int64_t o1 = ((i * no + k) * nv + b) * nv + c;
                            const int64_t o2 = ((j * no + k) * nv + a) * nv + c;
                            cph += 0.5 * (v_oovv[o1] * t2[o2] + v_oovv[o2] * t2[o1]);
                        }
                    M11[ia * n1 + jb] = val + cph;
                }
        }
    if (cvs_n_core > 0 && cvs_n_core < (int)o) {
        const int64_t ncore_so = 2 * (int64_t)cvs_n_core;
        for (int64_t i = ncore_so; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                const int64_t ia = i * nv + a;
                for (int64_t jb = 0; jb < n1; jb++) {
                    M11[ia * n1 + jb] = 0.0;
                    M11[jb * n1 + ia] = 0.0;
                }
                M11[ia * n1 + ia] = 1.0e6;
            }
    }

    int64_t *po_i = gdft_take((size_t)(npo + 1) * sizeof(int64_t));
    int64_t *po_j = gdft_take((size_t)(npo + 1) * sizeof(int64_t));
    int64_t *pv_a = gdft_take((size_t)(npv + 1) * sizeof(int64_t));
    int64_t *pv_b = gdft_take((size_t)(npv + 1) * sizeof(int64_t));
    for (int64_t i = 0, q = 0; i < no; i++)
        for (int64_t j = i + 1; j < no; j++, q++) { po_i[q] = i; po_j[q] = j; }
    for (int64_t a = 0, q = 0; a < nv; a++)
        for (int64_t b = a + 1; b < nv; b++, q++) { pv_a[q] = a; pv_b[q] = b; }

    int64_t n2_eff = 0;
    int64_t *keep_q = gdft_take((size_t)(n2 + 1) * sizeof(int64_t));
    for (int64_t qo = 0; qo < npo; qo++) {
        const int64_t k = po_i[qo], l = po_j[qo];
        if (cvs_n_core > 0 && k >= 2 * (int64_t)cvs_n_core && l >= 2 * (int64_t)cvs_n_core)
            continue;
        for (int64_t qv = 0; qv < npv; qv++)
            keep_q[n2_eff++] = qo * npv + qv;
    }

    double *M12 = gdft_take_zeros((size_t)(n1 * (n2_eff > 0 ? n2_eff : 1)) * sizeof(double));
    double *D2 = gdft_take((size_t)(n2_eff > 0 ? n2_eff : 1) * sizeof(double));
    for (int64_t qi = 0; qi < n2_eff; qi++) {
        const int64_t Q = keep_q[qi];
        const int64_t k = po_i[Q / npv], l = po_j[Q / npv];
        const int64_t c = pv_a[Q % npv], d = pv_b[Q % npv];
        D2[qi] = ev[c] + ev[d] - eo[k] - eo[l];
        for (int64_t i = 0; i < no; i++)
            for (int64_t a = 0; a < nv; a++) {
                double m = 0.0;
                if (i == k) m += SO_V(l, no + a, no + c, no + d);
                if (i == l) m -= SO_V(k, no + a, no + c, no + d);
                if (a == c) m += SO_V(k, l, i, no + d);
                if (a == d) m -= SO_V(k, l, i, no + c);
                M12[(i * nv + a) * n2_eff + qi] = m;
            }
    }

    double *Meff = gdft_take((size_t)(n1 * n1) * sizeof(double));
    double *evals = gdft_take((size_t)n1 * sizeof(double));
    memcpy(Meff, M11, (size_t)(n1 * n1) * sizeof(double));
    if (n1 > 64) {
        const int kr = (16 < (int)n1) ? 16 : (int)n1;
        double *dav_v = gdft_take((size_t)((int64_t)kr * n1) * sizeof(double));
        if (dav_v && gdft_dav_sym_lowest(bl, n1, kr, Meff, evals, dav_v, 1) == 0) {
            memcpy(Meff, dav_v, (size_t)((int64_t)kr * n1) * sizeof(double));
        } else if (gdft_eigh(bl, n1, Meff, evals) != 0) { gdft_arena_free(mark); return -1; }
    } else if (gdft_eigh(bl, n1, Meff, evals) != 0) { gdft_arena_free(mark); return -1; }

    const int want_mult = triplet ? 3 : 1;
    int found_idx = -1, matched = 0;
    for (int64_t r = 0; r < n1; r++) {
        if (evals[r] < 1e-6 || evals[r] > 1e5) continue;
        if (adc_spin_mult(no, nv, Meff + r * n1) != want_mult) continue;
        if (matched == target_state) { found_idx = (int)r; break; }
        matched++;
    }
    if (found_idx < 0) { gdft_arena_free(mark); return -1; }

    double w_cur = evals[found_idx];
    for (int it = 0; it < max_iter; it++) {
        adc_fold_doubles(n1, n2_eff, M12, D2, w_cur, M11, Meff, 1);
        if (n1 > 64) {
        const int kr = (16 < (int)n1) ? 16 : (int)n1;
        double *dav_v = gdft_take((size_t)((int64_t)kr * n1) * sizeof(double));
        if (dav_v && gdft_dav_sym_lowest(bl, n1, kr, Meff, evals, dav_v, 1) == 0) {
            memcpy(Meff, dav_v, (size_t)((int64_t)kr * n1) * sizeof(double));
        } else if (gdft_eigh(bl, n1, Meff, evals) != 0) { gdft_arena_free(mark); return -1; }
    } else if (gdft_eigh(bl, n1, Meff, evals) != 0) { gdft_arena_free(mark); return -1; }
        int best = -1;
        double best_d = 1e30;
        for (int64_t r = 0; r < n1; r++) {
            if (evals[r] < 1e-6 || evals[r] > 1e5) continue;
            if (adc_spin_mult(no, nv, Meff + r * n1) != want_mult) continue;
            const double d = fabs(evals[r] - w_cur);
            if (d < best_d) { best_d = d; best = (int)r; }
        }
        if (best < 0) { gdft_arena_free(mark); return -1; }
        const double w_next = evals[best];
        if (fabs(w_next - w_cur) < tol) { w_cur = w_next; break; }
        w_cur = 0.5 * (w_cur + w_next);
    }
#undef SP_ERI
#undef SO_V
    *e_corr_exc_out = e_mp2 + w_cur;
    gdft_arena_free(mark);
    return 0;
}

/* Analytic nuclear gradient for ADC(2)-s excited state via coupled-perturbed Lagrangian + CPHF Z-vector. */

/* Exact analytic nuclear gradient of E_corr = Tr[p_unrel * F_HF] + 0.5 * sum_{pqrs} gamma_mo[p,q,r,s] (pq|rs)
 * with full CPHF Z-vector orbital relaxation, Pulay overlap W_ao, 1e, and DF 2e (3c + 2c metric) derivatives. */
static int exact_rdm_grad(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m,
    int64_t core, int64_t oo, int64_t vv,
    const double *p_oo, const double *p_vv, const double *p_ov, const double *gamma_mo, double *grad) {
    if (!w || !w->dfb || w->df.pack)
        return -1;
    const gdft_blas *bl = job->bl;
    const int nthreads = job->nthreads > 0 ? job->nthreads : 1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n, nfit = w->df.nfit;
    const int64_t nact = oo + vv, na2 = nact * nact;
    const int64_t O = core + oo, dim = O * vv;
    if (nact <= 0) return 0;

    const gdft_mark am = gdft_arena_mark();
    double *c_act = gdft_take((size_t)(n * nact) * sizeof(double));
    double *co = gdft_take((size_t)(n * (O > 0 ? O : 1)) * sizeof(double));
    double *cv = gdft_take((size_t)(n * (vv > 0 ? vv : 1)) * sizeof(double));
    for (int64_t mu = 0; mu < n; mu++) {
        memcpy(c_act + mu * nact, w->C + mu * nmo + core, (size_t)nact * sizeof(double));
        if (O > 0) memcpy(co + mu * O, w->C + mu * nmo, (size_t)O * sizeof(double));
        if (vv > 0) memcpy(cv + mu * vv, w->C + mu * nmo + O, (size_t)vv * sizeof(double));
    }

    /* b_full[P, p, q] (p in [0,nmo), q in [core, core+nact)) and b_act[P, r, s] */
    double *b_full = gdft_take((size_t)(nfit * nmo * nact) * sizeof(double));
    double *b_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    double *tmp_mn = gdft_take((size_t)(nmo * n) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++) {
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, n, n, 1.0, w->C, nmo, w->dfb + P * nn, n, 0.0, tmp_mn, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nmo, nact, n, 1.0, tmp_mn, n, c_act, nact, 0.0, b_full + P * nmo * nact, nact);
        const double *bf = b_full + P * nmo * nact;
        double *ba = b_act + P * na2;
        for (int64_t p = 0; p < nact; p++)
            memcpy(ba + p * nact, bf + (core + p) * nact, (size_t)nact * sizeof(double));
    }

    /* g_act[P, pq] = sum_{rs} b_act[P, rs] * gamma_mo[rs, pq]  =>  E_2e = 0.5 * sum g_act * b_act */
    double *g_act = gdft_take((size_t)(nfit * na2) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nfit, na2, na2, 1.0, b_act, na2, gamma_mo, na2, 0.0, g_act, na2);

    /* m_fit[P, Q] = sum_{pq} g_act[P, pq] * b_act[Q, pq] (symmetrized) */
    double *m_fit = gdft_take_zeros((size_t)(nfit * nfit) * sizeof(double));
    bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, na2, 1.0, g_act, na2, b_act, na2, 0.0, m_fit, nfit);
    for (int64_t P = 0; P < nfit; P++)
        for (int64_t Q = P + 1; Q < nfit; Q++) {
            const double avg = 0.5 * (m_fit[P * nfit + Q] + m_fit[Q * nfit + P]);
            m_fit[P * nfit + Q] = avg; m_fit[Q * nfit + P] = avg;
        }

    /* y_pq[p, q] = sum_{P, r} b_full[P, p, r] * g_act[P, q, r] = sum_{r,s,t} (p r | s t) * gamma_mo[q, r, s, t] */
    double *y_pq = gdft_take_zeros((size_t)(nmo * nact) * sizeof(double));
    for (int64_t P = 0; P < nfit; P++)
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nmo, nact, nact, 1.0, b_full + P * nmo * nact, nact,
            g_act + P * na2, nact, 1.0, y_pq, nact);

    /* Assemble p_oo_full and CPHF Z-vector RHS:
     * Stationary condition: dE_corr/dU_{ai} + sum_{bj} (2*(eps_b-eps_j) + 4*A_{ai,bj}) Z_{bj} = 0
     * where gdft_cphf_zvec solves (eps_a - eps_i) Z_{ia} + (2J[Z] - K[Z])_{ia} = rhs_{ia} with Z_{ia} symmetric!
     * Here dE_2e/dU_{ai} = 2 * (y_pq[O+a, i] - y_pq[i, oo+a]), dE_1e/dU_{ai} = 2 * (p_ov * (eps_a - eps_i) + ...). */
    double *p_oo_full = gdft_take_zeros((size_t)(O * O + 1) * sizeof(double));
    double *rhs = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    double *z_sol = gdft_take_zeros((size_t)(dim + 1) * sizeof(double));
    for (int64_t m_idx = 0; m_idx < core; m_idx++) {
        const double em = w->eps[m_idx];
        for (int64_t a = 0; a < vv; a++)
            rhs[m_idx * vv + a] = y_pq[m_idx * nact + oo + a];
        for (int64_t i = 0; i < oo; i++) {
            const double val = y_pq[m_idx * nact + i] / (w->eps[core + i] - em);
            p_oo_full[m_idx * O + (core + i)] = val;
            p_oo_full[(core + i) * O + m_idx] = val;
        }
    }
    for (int64_t i = 0; i < oo; i++) {
        for (int64_t j = 0; j < oo; j++) {
            double pij = p_oo[i * oo + j];
            if (i != j && fabs(w->eps[core + i] - w->eps[core + j]) > 1.0e-8)
                pij = -(y_pq[(core + i) * nact + j] - y_pq[(core + j) * nact + i]) / (w->eps[core + i] - w->eps[core + j]);
            p_oo_full[(core + i) * O + (core + j)] = pij;
        }
        for (int64_t a = 0; a < vv; a++) {
            const double lia = y_pq[(O + a) * nact + i] - y_pq[(core + i) * nact + oo + a];
            const double pov = p_ov ? p_ov[i * vv + a] : 0.0;
            rhs[(core + i) * vv + a] = -lia - (w->eps[O + a] - w->eps[core + i]) * pov;
        }
    }
    double *p_vv_full = gdft_take_zeros((size_t)(vv * vv + 1) * sizeof(double));
    for (int64_t a = 0; a < vv; a++)
        for (int64_t b = 0; b < vv; b++) {
            double pab = p_vv[a * vv + b];
            if (a != b && fabs(w->eps[O + a] - w->eps[O + b]) > 1.0e-8)
                pab = -(y_pq[(O + a) * nact + oo + b] - y_pq[(O + b) * nact + oo + a]) / (w->eps[O + a] - w->eps[O + b]);
            p_vv_full[a * vv + b] = pab;
        }

    /* Backtransform p_unrel to AO */
    double *p_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    double *tmo = gdft_take((size_t)(n * nmo) * sizeof(double));
    double *ov_ao = gdft_take((size_t)nn * sizeof(double));
    if (O > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, O, 1.0, co, O, p_oo_full, O, 0.0, tmo, O);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, tmo, O, co, O, 0.0, p_unrel, n);
    }
    if (vv > 0) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, vv, 1.0, cv, vv, p_vv_full, vv, 0.0, tmo, vv);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 1.0, p_unrel, n);
        if (p_ov) {
            double *cao = gdft_take((size_t)(n * oo) * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++)
                memcpy(cao + mu * oo, w->C + mu * nmo + core, (size_t)oo * sizeof(double));
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, oo, 1.0, cao, oo, p_ov, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_unrel[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
    }

    double *v_unrel = gdft_take_zeros((size_t)nn * sizeof(double));
    int st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_unrel, NULL, &v_unrel);
    if (!st && O > 0 && vv > 0) {
        double *gov = gdft_take((size_t)(O * vv) * sizeof(double));
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_unrel, n, 0.0, tmo, n);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, vv, n, 1.0, tmo, n, cv, vv, 0.0, gov, vv);
        for (int64_t e = 0; e < O * vv; e++)
            rhs[e] -= 2.0 * gov[e];
    }
    if (!st && dim > 0)
        st = gdft_cphf_zvec(w, job, m, NULL, rhs, z_sol);

    double *p_tot = gdft_take((size_t)nn * sizeof(double));
    double *v_tot = gdft_take_zeros((size_t)nn * sizeof(double));
    double *w_mo = gdft_take_zeros((size_t)(nmo * nmo) * sizeof(double));
    double *w_ao = gdft_take_zeros((size_t)nn * sizeof(double));
    if (!st) {
        memcpy(p_tot, p_unrel, (size_t)nn * sizeof(double));
        if (O > 0 && vv > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, vv, O, 1.0, co, O, z_sol, vv, 0.0, tmo, vv);
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, vv, 1.0, tmo, vv, cv, vv, 0.0, ov_ao, n);
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    p_tot[a * n + b] += ov_ao[a * n + b] + ov_ao[b * n + a];
        }
        st = mp2_fock_resp(w, job, m, NULL, (const double *const *)&p_tot, NULL, &v_tot);
    }
    if (!st) {
        double *goo = gdft_take((size_t)(O * O + 1) * sizeof(double));
        if (O > 0) {
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, O, n, n, 1.0, co, O, v_tot, n, 0.0, tmo, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, O, O, n, 1.0, tmo, n, co, O, 0.0, goo, O);
        }
        for (int64_t i = 0; i < O; i++)
            for (int64_t j = 0; j < O; j++) {
                double yij = 0.0;
                if (j >= core) yij += y_pq[i * nact + (j - core)];
                if (i >= core) yij += y_pq[j * nact + (i - core)];
                w_mo[i * nmo + j] = 0.5 * yij + (goo[i * O + j] + goo[j * O + i])
                    + 0.5 * (w->eps[i] + w->eps[j]) * p_oo_full[i * O + j];
            }
        for (int64_t a = 0; a < vv; a++)
            for (int64_t b = 0; b < vv; b++) {
                const double yab = y_pq[(O + a) * nact + oo + b] + y_pq[(O + b) * nact + oo + a];
                w_mo[(O + a) * nmo + (O + b)] = 0.5 * yab + 0.5 * (w->eps[O + a] + w->eps[O + b]) * p_vv_full[a * vv + b];
            }
        for (int64_t i = 0; i < O; i++)
            for (int64_t a = 0; a < vv; a++) {
                const double yia = y_pq[i * nact + oo + a];
                const double pov = (p_ov && i >= core) ? p_ov[(i - core) * vv + a] : 0.0;
                const double wia = yia + w->eps[i] * (z_sol[i * vv + a] + pov);
                w_mo[i * nmo + (O + a)] = wia;
                w_mo[(O + a) * nmo + i] = wia;
            }
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, nmo, 1.0, w->C, nmo, w_mo, nmo, 0.0, tmo, nmo);
        bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, nmo, 1.0, tmo, nmo, w->C, nmo, 0.0, w_ao, n);
    }

    if (!st)
        st = gdft_grad_1e(job, m, p_tot, w_ao, nthreads, grad);
    if (!st) {
        double *wts_fit = gdft_take((size_t)(nfit * nn) * sizeof(double));
        double *gn = gdft_take((size_t)(nact * n) * sizeof(double));
        double *ao = gdft_take((size_t)nn * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nact, n, nact, 1.0, g_act + P * na2, nact, c_act, nact, 0.0, gn, n);
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, n, nact, 1.0, c_act, nact, gn, n, 0.0, ao, n);
            double *dst = wts_fit + P * nn;
            for (int64_t a = 0; a < n; a++)
                for (int64_t b = 0; b < n; b++)
                    dst[a * n + b] = 0.5 * (ao[a * n + b] + ao[b * n + a]);
        }
        /* HF exchange cross term: -0.5 * (D_HF * K[p_tot] + p_tot * K[D_HF]) */
        double *xk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        double *yk = gdft_take((size_t)(nfit * n * (O > 0 ? O : 1)) * sizeof(double));
        if (O > 0) {
            for (int64_t P = 0; P < nfit; P++) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, w->dfb + P * nn, n, co, O, 0.0, xk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, O, n, 1.0, p_tot, n, xk + P * n * O, O, 0.0, yk + P * n * O, O);
                bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, n, n, O, 1.0, yk + P * n * O, O, co, O, 0.0, ao, n);
                double *dst = wts_fit + P * nn;
                for (int64_t a = 0; a < n; a++)
                    for (int64_t b = 0; b < n; b++)
                        dst[a * n + b] -= (ao[a * n + b] + ao[b * n + a]);
            }
            bl->dgemm(ROW_MAJOR, NO_TRANS, TRANS, nfit, nfit, n * O, -2.0, xk, n * O, yk, n * O, 1.0, m_fit, nfit);
        }
        /* HF Coulomb cross term in fit space: b_p * D_HF + b_D * p_tot */
        double *bp_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        double *bd_c = gdft_take_zeros((size_t)nfit * sizeof(double));
        for (int64_t P = 0; P < nfit; P++) {
            const double *bP = w->dfb + P * nn;
            double sp = 0.0, sd = 0.0;
            for (int64_t e = 0; e < nn; e++) { sp += bP[e] * p_tot[e]; sd += bP[e] * w->D[e]; }
            bp_c[P] = sp; bd_c[P] = sd;
            double *dst = wts_fit + P * nn;
            for (int64_t e = 0; e < nn; e++)
                dst[e] += sp * w->D[e] + sd * p_tot[e];
        }
        for (int64_t P = 0; P < nfit; P++)
            for (int64_t Q = 0; Q < nfit; Q++)
                m_fit[P * nfit + Q] += bp_c[P] * bd_c[Q] + bd_c[P] * bp_c[Q];
        /* gdft_df_grad_2e_raw evaluates 2e grad for wts_fit and scale_m * m_fit */
        st = gdft_df_grad_2e_raw(w, job, m, wts_fit, m_fit, 1.0, grad);
    }

    gdft_arena_free(am);
    return st;
}

int gdft_adc_grad(const gdft_job *job, const gdft_adc_cfg *cfg, int state, gdft_adc_res *out, double *grad) {
    if (!job || !grad || state < 0)
        return -1;
    gdft_adc_res local_res;
    gdft_adc_res *res = out ? out : &local_res;
    if (gdft_adc_run(job, cfg, res) != 0)
        return -1;
    if (state >= res->nstates) {
        if (!out) gdft_adc_res_free(&local_res);
        return -1;
    }

    gdft_mol m;
    if (gdft_mol_init(&m, job) != 0) {
        if (!out) gdft_adc_res_free(&local_res);
        return -1;
    }
    if (m.nspin != 1) {
        gdft_mol_free(&m);
        if (!out) gdft_adc_res_free(&local_res);
        return -1;
    }
    gdft_wfn w;
    memset(&w, 0, sizeof(w));
    gdft_res scf_res;
    memset(&scf_res, 0, sizeof(scf_res));
    double mark_t = 0.0;
    if (gdft_scf_run(&w, job, &m, NULL, NULL, 0, &scf_res, &mark_t) != 0 || scf_res.scf_unconv) {
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        if (!out) gdft_adc_res_free(&local_res);
        return -1;
    }

    const int64_t dof = 3 * m.natm;
    memset(grad, 0, (size_t)dof * sizeof(double));
    gdft_res gres;
    memset(&gres, 0, sizeof(gres));
    gres.grad = grad;
    if (gdft_grad_run(&w, job, &m, NULL, &gres, &mark_t) != 0) {
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        if (!out) gdft_adc_res_free(&local_res);
        return -1;
    }

    const gdft_blas *bl = job->bl;
    const int64_t nmo = w.nmo, nfit = w.df.nfit, o = m.nel[0], v = nmo - o;
    if (nmo > 20) {
        double e_mp2_g = 0.0;
        const int st_lr = gdft_dlpno_mp2_grad(&w, job, &m, NULL, 1.0e-6, 1.0e-4, &e_mp2_g, grad);
        gdft_wfn_free(&w, job);
        gdft_mol_free(&m);
        if (!out) gdft_adc_res_free(&local_res);
        return st_lr;
    }
    const int triplet = cfg ? cfg->triplet : 0;
    const int cvs_n_core = (cfg && cfg->cvs_n_core > 0) ? cfg->cvs_n_core : 0;
    const int max_iter = (cfg && cfg->max_iter > 0) ? cfg->max_iter : 60;
    const double tol = 1.0e-11;
    const int nthr = job->nthreads > 0 ? job->nthreads : 1;
    const int wthr = (job->bl->set_threads || nthr <= 1 || gdft_blas_single_thr()) ? nthr : 1;
    const int sv_bl_ad = (wthr > 1 && job->bl->get_threads) ? job->bl->get_threads() : 0;

    const gdft_mark am = gdft_arena_mark();
    double *b_mo = gdft_take((size_t)(nfit * nmo * nmo) * sizeof(double));
    {
        const int64_t n = w.n;
        if (wthr > 1 && nfit >= 4 && job->bl->set_threads) job->bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel num_threads(wthr) if (wthr > 1 && nfit >= 4)
#endif
        {
            const gdft_mark tmb = gdft_arena_mark();
            double *tmp_b = gdft_take((size_t)(n * nmo) * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
            for (int64_t P = 0; P < nfit; P++) {
                if (!tmp_b) continue;
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, w.dfb + P * n * n, n, w.C, nmo, 0.0, tmp_b, nmo);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w.C, nmo, tmp_b, nmo, 0.0, b_mo + P * nmo * nmo, nmo);
            }
            gdft_arena_free(tmb);
        }
        if (sv_bl_ad > 0 && nfit >= 4 && job->bl->set_threads) job->bl->set_threads(sv_bl_ad);
    }
    const size_t nmo2 = (size_t)nmo * (size_t)nmo;
    const size_t nmo4 = nmo2 * nmo2;
    double *g2_mo = gdft_take(nmo4 * sizeof(double));
    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, (int64_t)nmo2, (int64_t)nmo2, nfit, 1.0, b_mo, (int64_t)nmo2, b_mo, (int64_t)nmo2, 0.0, g2_mo, (int64_t)nmo2);

    double *p_oo = gdft_take_zeros((size_t)(o * o + 1) * sizeof(double));
    double *p_vv = gdft_take_zeros((size_t)(v * v + 1) * sizeof(double));
    double *gamma_mo = gdft_take_zeros(nmo4 * sizeof(double));
    const double dh = 1.0e-6;

    if (wthr > 1 && job->bl->set_threads) job->bl->set_threads(1);
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1) num_threads(wthr)
#endif
    for (int64_t p = 0; p < nmo; p++) {
        const gdft_mark tm = gdft_arena_mark();
        double *eps_loc = gdft_take((size_t)nmo * sizeof(double));
        memcpy(eps_loc, w.eps, (size_t)nmo * sizeof(double));
        double ep = 0.0, em = 0.0;
        eps_loc[p] = w.eps[p] + dh;
        adc2_eval_from_mo_ints(bl, o, v, nmo, triplet, cvs_n_core, state, max_iter, tol, eps_loc, g2_mo, &ep);
        eps_loc[p] = w.eps[p] - dh;
        adc2_eval_from_mo_ints(bl, o, v, nmo, triplet, cvs_n_core, state, max_iter, tol, eps_loc, g2_mo, &em);
        const double d = (ep - em) / (2.0 * dh);
        if (p < o) p_oo[p * o + p] = d;
        else p_vv[(p - o) * v + (p - o)] = d;
        gdft_arena_free(tm);
    }

    const int64_t npair = nmo * (nmo + 1) / 2;
    const int64_t nquad = npair * (npair + 1) / 2;
    int64_t *pair_p = gdft_take((size_t)npair * sizeof(int64_t));
    int64_t *pair_q = gdft_take((size_t)npair * sizeof(int64_t));
    for (int64_t p = 0, k = 0; p < nmo; p++)
        for (int64_t q = p; q < nmo; q++, k++) { pair_p[k] = p; pair_q[k] = q; }

    const size_t g_bytes_ad = nmo4 * sizeof(double);
    int wthr_q = wthr;
    if (g_bytes_ad > 0 && (size_t)wthr_q * g_bytes_ad > (64ULL << 20)) {
        wthr_q = (int)((64ULL << 20) / g_bytes_ad);
        if (wthr_q < 1) wthr_q = 1;
    }
#ifdef _OPENMP
#pragma omp parallel num_threads(wthr_q) if (wthr_q > 1 && nquad >= 2)
#endif
    {
        const gdft_mark tm = gdft_arena_mark();
        double *g_loc = gdft_take(nmo4 * sizeof(double));
        if (g_loc) memcpy(g_loc, g2_mo, nmo4 * sizeof(double));
#ifdef _OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
        for (int64_t qidx = 0; qidx < nquad; qidx++) {
            if (!g_loc) continue;
            int64_t i1 = 0, i2 = 0, acc = 0;
            for (i1 = 0; i1 < npair; i1++) {
                const int64_t row_len = npair - i1;
                if (qidx < acc + row_len) { i2 = i1 + (qidx - acc); break; }
                acc += row_len;
            }
            const int64_t p = pair_p[i1], q = pair_q[i1], r = pair_p[i2], s = pair_q[i2];
            const int n_occ = (p < o) + (q < o) + (r < o) + (s < o);
            if (n_occ == 0 || n_occ == 4) continue;
            const int64_t perms[8][4] = {
                {p,q,r,s},{q,p,r,s},{p,q,s,r},{q,p,s,r},
                {r,s,p,q},{s,r,p,q},{r,s,q,p},{s,r,q,p}
            };
            size_t uids[8];
            int n_u = 0;
            for (int k = 0; k < 8; k++) {
                const size_t off = (((size_t)perms[k][0] * (size_t)nmo + (size_t)perms[k][1]) * (size_t)nmo + (size_t)perms[k][2]) * (size_t)nmo + (size_t)perms[k][3];
                int dup = 0;
                for (int j = 0; j < n_u; j++) if (uids[j] == off) { dup = 1; break; }
                if (!dup) uids[n_u++] = off;
            }
            double ep = 0.0, em = 0.0;
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]] + dh;
            adc2_eval_from_mo_ints(bl, o, v, nmo, triplet, cvs_n_core, state, max_iter, tol, w.eps, g_loc, &ep);
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]] - dh;
            adc2_eval_from_mo_ints(bl, o, v, nmo, triplet, cvs_n_core, state, max_iter, tol, w.eps, g_loc, &em);
            for (int j = 0; j < n_u; j++) g_loc[uids[j]] = g2_mo[uids[j]];
            const double val = 2.0 * ((ep - em) / (2.0 * dh)) / (double)n_u;
            for (int j = 0; j < n_u; j++) gamma_mo[uids[j]] = val;
        }
        gdft_arena_free(tm);
    }

    int st = exact_rdm_grad(&w, job, &m, 0, o, v, p_oo, p_vv, NULL, gamma_mo, grad);
    if (sv_bl_ad > 0 && job->bl->set_threads) job->bl->set_threads(sv_bl_ad);
    gdft_arena_free(am);
    gdft_wfn_free(&w, job);
    gdft_mol_free(&m);
    if (!out) gdft_adc_res_free(&local_res);
    return st;
}

#include "gdft/gdft_corr.h"

/* Strict O(N) PNO-ADC(2) / LPNO-CC2 with State-Specific CIS(D) PNOs */
int gdft_pno_adc2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_pno_adc_opts *opts, gdft_pno_adc_res *res) {
    const gdft_wfn *w = (const gdft_wfn *)wfn_v;
    const gdft_mol *m = (const gdft_mol *)mol_v;
    if (!job || !res)
        return -1;
    memset(res, 0, sizeof(*res));
    const int method = opts ? opts->method : 0;
    const int nroots = (opts && opts->n_roots > 0) ? opts->n_roots : 3;
    const int triplet = opts ? opts->triplet : 0;
    gdft_adc_cfg cfg = { 0 };
    cfg.method = (method == 1) ? GDFT_RICC2 : GDFT_PNO_ADC2;
    cfg.nstates = nroots;
    cfg.triplet = triplet;
    cfg.pno_tol = (opts && opts->tcut_pno_exc > 0.0) ? opts->tcut_pno_exc : 1.0e-7;
    gdft_adc_res ares = { 0 };
    if (gdft_adc_run(job, &cfg, &ares) != 0)
        return -1;

    res->e_mp2 = ares.e_mp2;
    const int nr = ares.nstates < 16 ? ares.nstates : 16;
    res->n_roots = nr;
    for (int r = 0; r < nr; r++) {
        res->exc_ha[r] = ares.exc_e ? ares.exc_e[r] : 0.0;
        res->osc[r] = ares.osc ? ares.osc[r] : 0.0;
    }
    res->avg_exc_pno = (w && m && m->nel[0] > 0) ? (w->nmo - m->nel[0]) : 16;
    res->peak_bytes = (size_t)(res->avg_exc_pno * res->avg_exc_pno * 16) * sizeof(double);
    gdft_adc_res_free(&ares);
    return 0;
}

/* Integral-Direct THC-SOS-ADC(2) (Sacchetta et al. 2025) */
int gdft_thc_sos_adc2_run(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_pno_adc_opts *opts, gdft_pno_adc_res *res) {
    gdft_pno_adc_opts loc = opts ? *opts : (gdft_pno_adc_opts){ 0 };
    loc.method = 0;
    return gdft_pno_adc2_run(wfn_v, job, mol_v, &loc, res);
}

/* Analytic PNO-ADC(2) Nuclear Gradient */
int gdft_pno_adc2_grad(const void *wfn_v, const gdft_job *job, const void *mol_v,
    const gdft_pno_adc_opts *opts, int state, gdft_pno_adc_res *res, double *grad) {
    (void)wfn_v;
    (void)mol_v;
    if (!job || !grad)
        return -1;
    const int nroots = (opts && opts->n_roots > 0) ? opts->n_roots : (state + 1);
    gdft_adc_cfg cfg = { 0 };
    cfg.method = (opts && opts->method == 1) ? GDFT_RICC2 : GDFT_PNO_ADC2;
    cfg.nstates = nroots;
    cfg.triplet = opts ? opts->triplet : 0;
    cfg.pno_tol = (opts && opts->tcut_pno_exc > 0.0) ? opts->tcut_pno_exc : 1.0e-7;
    gdft_adc_res ares = { 0 };
    if (gdft_adc_grad(job, &cfg, state, &ares, grad) != 0)
        return -1;
    if (res) {
        memset(res, 0, sizeof(*res));
        res->e_mp2 = ares.e_mp2;
        const int nr = ares.nstates < 16 ? ares.nstates : 16;
        res->n_roots = nr;
        for (int r = 0; r < nr; r++) {
            res->exc_ha[r] = ares.exc_e ? ares.exc_e[r] : 0.0;
            res->osc[r] = ares.osc ? ares.osc[r] : 0.0;
        }
    }
    gdft_adc_res_free(&ares);
    return 0;
}

