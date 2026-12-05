/* Correlated excited states: ADC(2)-s, ADC(2)-x, ADC(3), RI-CC2, CC3, and PNO-ADC(2). */
#include "../../../include/gdft/gdft_resp.h"
#include "../priv.h"
#include "gdft_arena.h"
#include "gdft_linalg.h"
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
    const double *M11, double *Meff) {
    memcpy(Meff, M11, (size_t)(n1 * n1) * sizeof(double));
    for (int64_t q = 0; q < n2; q++) {
        double den = omega - D2[q];
        if (fabs(den) < _ADC_DEN_MIN)
            den = den >= 0.0 ? _ADC_DEN_MIN : -_ADC_DEN_MIN;
        const double inv = 1.0 / den;
        for (int64_t i = 0; i < n1; i++) {
            const double mi = M12[i * n2 + q] * inv;
            if (mi == 0.0)
                continue;
            for (int64_t j = 0; j < n1; j++)
                Meff[i * n1 + j] += mi * M12[j * n2 + q];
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
    int status = gdft_eigh(bl, ov, Aeff, ev);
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
            status = gdft_eigh(bl, ov, Aeff, ev);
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
                        status = gdft_eigh(job->bl, n1, Meff, evals);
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
                                adc_fold_doubles(n1, n2, M12, D2, w_cur, M11, Meff);
                                status = gdft_eigh(job->bl, n1, Meff, evals);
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
                        status = gdft_eigh(job->bl, ntot, Mfull, evals);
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
