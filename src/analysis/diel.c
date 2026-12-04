/* Shimazaki plane-wave integrals, RPA static dielectric function, molecular volume, and DDH parameterization. */
#include "../../include/gdft/gdft_diel.h"
#include "../../include/gdft/gdft_trc.h"
#include "../integrals/cint3c_tbl.h"
#include "gdft_arena.h"
#include "gdft_common.h"
#include "gdft_parallel.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* libcint slot indices (matching cint.h without requiring external include) */
enum {
    _ATM_SLOTS = 6,
    _PTR_COORD = 1,
    _BAS_SLOTS = 8,
    _ATOM_OF = 0,
    _ANG_OF = 1,
    _NPRIM_OF = 2,
    _NCTR_OF = 3,
    _PTR_EXP = 5,
    _PTR_COEFF = 6
};

static const int _DIEL_CART_N[5] = { 1, 3, 6, 10, 15 };
static const int _DIEL_SPH_N[5] = { 1, 3, 5, 7, 9 };

/* Lexicographic (lx, ly, lz) Cartesian powers for l = 0..4 (matching libcint c2s ordering) */
static const int _CART_POW[5][15][3] = {
    { { 0, 0, 0 } },
    { { 1, 0, 0 }, { 0, 1, 0 }, { 0, 0, 1 } },
    { { 2, 0, 0 }, { 1, 1, 0 }, { 1, 0, 1 }, { 0, 2, 0 }, { 0, 1, 1 }, { 0, 0, 2 } },
    { { 3, 0, 0 }, { 2, 1, 0 }, { 2, 0, 1 }, { 1, 2, 0 }, { 1, 1, 1 }, { 1, 0, 2 }, { 0, 3, 0 }, { 0, 2, 1 },
        { 0, 1, 2 }, { 0, 0, 3 } },
    { { 4, 0, 0 }, { 3, 1, 0 }, { 3, 0, 1 }, { 2, 2, 0 }, { 2, 1, 1 }, { 2, 0, 2 }, { 1, 3, 0 }, { 1, 2, 1 },
        { 1, 1, 2 }, { 1, 0, 3 }, { 0, 4, 0 }, { 0, 3, 1 }, { 0, 2, 2 }, { 0, 1, 3 }, { 0, 0, 4 } }
};

/* 1D complex Obara-Saika recurrence for I(a, b) = int (x-A)^a (x-B)^b exp(-ga(x-A)^2 - gb(x-B)^2 + i q x) dx.
 * Uses libcint env double precision internally for numerical stability of high-angular-momentum recurrences. */
static inline void _os_1d(int la, int lb, double ga, double ra, double gb, double rb, double q, /* libcint env double */
    double *restrict ire, double *restrict iim) { /* libcint env double */
    const double p = ga + gb; /* libcint env double */
    const double inv_2p = 0.5 / p; /* libcint env double */
    const double px = (ga * ra + gb * rb) / p; /* libcint env double */
    const double dx = ra - rb; /* libcint env double */
    const double pa = px - ra; /* libcint env double */
    const double pb = px - rb; /* libcint env double */
    const double qp = q * inv_2p; /* libcint env double */
    const double fac = sqrt(M_PI / p) * exp(-(ga * gb / p) * dx * dx - 0.25 * q * q / p); /* libcint env double */
    const double phase = q * px; /* libcint env double */
    const int str = lb + 1;
    ire[0] = fac * cos(phase);
    iim[0] = fac * sin(phase);
    for (int a = 0; a < la; a++) {
        const double r0 = ire[a * str]; /* libcint env double */
        const double m0 = iim[a * str]; /* libcint env double */
        double rr = pa * r0 - qp * m0; /* libcint env double */
        double mm = pa * m0 + qp * r0; /* libcint env double */
        if (a > 0) {
            const double c = (double)a * inv_2p; /* libcint env double */
            rr += c * ire[(a - 1) * str];
            mm += c * iim[(a - 1) * str];
        }
        ire[(a + 1) * str] = rr;
        iim[(a + 1) * str] = mm;
    }
    for (int b = 0; b < lb; b++) {
        for (int a = 0; a <= la; a++) {
            const double r0 = ire[a * str + b]; /* libcint env double */
            const double m0 = iim[a * str + b]; /* libcint env double */
            double rr = pb * r0 - qp * m0; /* libcint env double */
            double mm = pb * m0 + qp * r0; /* libcint env double */
            if (a > 0) {
                const double ca = (double)a * inv_2p; /* libcint env double */
                rr += ca * ire[(a - 1) * str + b];
                mm += ca * iim[(a - 1) * str + b];
            }
            if (b > 0) {
                const double cb = (double)b * inv_2p; /* libcint env double */
                rr += cb * ire[a * str + (b - 1)];
                mm += cb * iim[a * str + (b - 1)];
            }
            ire[a * str + (b + 1)] = rr;
            iim[a * str + (b + 1)] = mm;
        }
    }
}

/* Transform a 2D Cartesian block (nci_c x ncj_c) to libcint spherical or Cartesian (6D/10F) basis. */
static inline void _c2s_2d(int li, int lj, int cart_i, int cart_j, const double *restrict cart, /* libcint env double */
    double *restrict out) { /* libcint env double */
    const int nci_c = _DIEL_CART_N[li], ncj_c = _DIEL_CART_N[lj];
    const int nci_o = cart_i ? nci_c : _DIEL_SPH_N[li];
    const int ncj_o = cart_j ? ncj_c : _DIEL_SPH_N[lj];
    /* libcint env double */
    const double *ti = (li == 0) ? &_C2S_0[0][0]
        : (li == 1)              ? &_C2S_1[0][0]
        : (li == 2)              ? &_C2S_2[0][0]
        : (li == 3)              ? &_C2S_3[0][0]
                                 : &_C2S_4[0][0];
    const double *tj = (lj == 0) ? &_C2S_0[0][0] /* libcint env double */
        : (lj == 1)              ? &_C2S_1[0][0]
        : (lj == 2)              ? &_C2S_2[0][0]
        : (lj == 3)              ? &_C2S_3[0][0]
                                 : &_C2S_4[0][0];
    double tmp[15 * 15]; /* libcint env double */
    if (cart_j) {
        memcpy(tmp, cart, (size_t)(nci_c * ncj_c) * sizeof(double)); /* libcint env double */
    } else {
        for (int ci = 0; ci < nci_c; ci++) {
            for (int sj = 0; sj < ncj_o; sj++) {
                double v = 0.0; /* libcint env double */
                for (int cj = 0; cj < ncj_c; cj++)
                    v += cart[ci * ncj_c + cj] * tj[cj * ncj_o + sj];
                tmp[ci * ncj_o + sj] = v;
            }
        }
    }
    if (cart_i) {
        memcpy(out, tmp, (size_t)(nci_o * ncj_o) * sizeof(double)); /* libcint env double */
    } else {
        for (int si = 0; si < nci_o; si++) {
            for (int sj = 0; sj < ncj_o; sj++) {
                double v = 0.0; /* libcint env double */
                for (int ci = 0; ci < nci_c; ci++)
                    v += ti[ci * nci_o + si] * tmp[ci * ncj_o + sj];
                out[si * ncj_o + sj] = v;
            }
        }
    }
}



int gdft_diel_iexp(const int *restrict atm, int natm, const int *restrict bas, int nbas,
    const double *restrict env, const int64_t *restrict ao_offs, const double qvec[3], int nthreads,
    double *restrict out_re, double *restrict out_im) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nbas", nbas);
    if (!atm || !bas || !env || !ao_offs || !qvec || !out_re || !out_im || natm <= 0 || nbas <= 0)
        return -1;
    const int64_t nao = ao_offs[nbas];
    if (nao <= 0)
        return -1;
    for (int s = 0; s < nbas; s++) {
        const int l = bas[s * _BAS_SLOTS + _ANG_OF];
        if (l < 0 || l > 4)
            return -2;
    }
    memset(out_re, 0, (size_t)(nao * nao) * sizeof(double));
    memset(out_im, 0, (size_t)(nao * nao) * sizeof(double));

    const int64_t npair = ((int64_t)nbas * ((int64_t)nbas + 1)) / 2;
    const int nth = (nthreads > 1 ? nthreads : 1);
    const double qx = qvec[0], qy = qvec[1], qz = qvec[2]; /* libcint env double */

    int err = 0;
#ifdef _OPENMP
#pragma omp parallel for schedule(guided) num_threads(nth) reduction(| : err)
#endif
    for (int p = 0; p < nbas; p++) {
        const int at_p = bas[p * _BAS_SLOTS + _ATOM_OF];
        const int lp = bas[p * _BAS_SLOTS + _ANG_OF];
        const int np_p = bas[p * _BAS_SLOTS + _NPRIM_OF];
        const int nc_p = bas[p * _BAS_SLOTS + _NCTR_OF];
        const double *rp = env + atm[at_p * _ATM_SLOTS + _PTR_COORD]; /* libcint env double */
        const double *ep = env + bas[p * _BAS_SLOTS + _PTR_EXP]; /* libcint env double */
        const double *cp = env + bas[p * _BAS_SLOTS + _PTR_COEFF]; /* libcint env double */
        const int ncp_c = _DIEL_CART_N[lp];
        const int cart_p = (lp >= 2 && (ao_offs[p + 1] - ao_offs[p]) == (int64_t)nc_p * ncp_c);
        const int ncp_s = cart_p ? ncp_c : _DIEL_SPH_N[lp];
        const int64_t off_p = ao_offs[p];

        for (int q = p; q < nbas; q++) {
            const int at_q = bas[q * _BAS_SLOTS + _ATOM_OF];
            const int lq = bas[q * _BAS_SLOTS + _ANG_OF];
            const int np_q = bas[q * _BAS_SLOTS + _NPRIM_OF];
            const int nc_q = bas[q * _BAS_SLOTS + _NCTR_OF];
            const double *rq = env + atm[at_q * _ATM_SLOTS + _PTR_COORD]; /* libcint env double */
            const double *eq = env + bas[q * _BAS_SLOTS + _PTR_EXP]; /* libcint env double */
            const double *cq = env + bas[q * _BAS_SLOTS + _PTR_COEFF]; /* libcint env double */
            const int ncq_c = _DIEL_CART_N[lq];
            const int cart_q = (lq >= 2 && (ao_offs[q + 1] - ao_offs[q]) == (int64_t)nc_q * ncq_c);
            const int ncq_s = cart_q ? ncq_c : _DIEL_SPH_N[lq];
            const int64_t off_q = ao_offs[q];
            const int str = lq + 1;

            double ix_re[25], ix_im[25], iy_re[25], iy_im[25], iz_re[25], iz_im[25]; /* libcint env double */
            double cart_re[225], cart_im[225], sph_re[225], sph_im[225]; /* libcint env double */

            for (int kp = 0; kp < nc_p; kp++) {
                for (int kq = 0; kq < nc_q; kq++) {
                    memset(cart_re, 0, (size_t)(ncp_c * ncq_c) * sizeof(double)); /* libcint env double */
                    memset(cart_im, 0, (size_t)(ncp_c * ncq_c) * sizeof(double)); /* libcint env double */
                    for (int ip = 0; ip < np_p; ip++) {
                        const double dp = cp[kp * np_p + ip]; /* libcint env double */
                        if (dp == 0.0)
                            continue;
                        for (int iq = 0; iq < np_q; iq++) {
                            const double dq = cq[kq * np_q + iq]; /* libcint env double */
                            if (dq == 0.0)
                                continue;
                            const double dd = dp * dq; /* libcint env double */
                            _os_1d(lp, lq, ep[ip], rp[0], eq[iq], rq[0], qx, ix_re, ix_im);
                            _os_1d(lp, lq, ep[ip], rp[1], eq[iq], rq[1], qy, iy_re, iy_im);
                            _os_1d(lp, lq, ep[ip], rp[2], eq[iq], rq[2], qz, iz_re, iz_im);
                            for (int ci = 0; ci < ncp_c; ci++) {
                                const int ax = _CART_POW[lp][ci][0];
                                const int ay = _CART_POW[lp][ci][1];
                                const int az = _CART_POW[lp][ci][2];
                                for (int cj = 0; cj < ncq_c; cj++) {
                                    const int bx = _CART_POW[lq][cj][0];
                                    const int by = _CART_POW[lq][cj][1];
                                    const int bz = _CART_POW[lq][cj][2];
                                    const double xr = ix_re[ax * str + bx], xi = ix_im[ax * str + bx]; /* libcint env double */
                                    const double yr = iy_re[ay * str + by], yi = iy_im[ay * str + by]; /* libcint env double */
                                    const double zr = iz_re[az * str + bz], zi = iz_im[az * str + bz]; /* libcint env double */
                                    const double xyr = xr * yr - xi * yi; /* libcint env double */
                                    const double xyi = xr * yi + xi * yr; /* libcint env double */
                                    cart_re[ci * ncq_c + cj] += dd * (xyr * zr - xyi * zi);
                                    cart_im[ci * ncq_c + cj] += dd * (xyr * zi + xyi * zr);
                                }
                            }
                        }
                    }
                    _c2s_2d(lp, lq, cart_p, cart_q, cart_re, sph_re);
                    _c2s_2d(lp, lq, cart_p, cart_q, cart_im, sph_im);
                    const int64_t row0 = off_p + (int64_t)kp * ncp_s;
                    const int64_t col0 = off_q + (int64_t)kq * ncq_s;
                    for (int si = 0; si < ncp_s; si++) {
                        const int64_t gi = row0 + si;
                        for (int sj = 0; sj < ncq_s; sj++) {
                            const int64_t gj = col0 + sj;
                            const double vre = (double)sph_re[si * ncq_s + sj];
                            const double vim = (double)sph_im[si * ncq_s + sj];
                            out_re[gi * nao + gj] = vre;
                            out_im[gi * nao + gj] = vim;
                            if (p != q || kp != kq) {
                                out_re[gj * nao + gi] = vre;
                                out_im[gj * nao + gi] = vim;
                            }
                        }
                    }
                }
            }
        }
    }
    return err;
}

double gdft_diel_volume(const double *restrict rho, const double *restrict wt, const int *restrict pt_atm,
    int64_t np, int nspin, int natm, double rho_cut, double *restrict vol_atm) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("np", np);
    if (!rho || !wt || np <= 0 || (nspin != 1 && nspin != 2))
        return 0.0;
    const double cut = (rho_cut > 0.0) ? rho_cut : 1.0e-3;
    if (vol_atm && natm > 0)
        memset(vol_atm, 0, (size_t)natm * sizeof(double));
    double vol = 0.0; /* api double accumulator */
    if (nspin == 1) {
        for (int64_t p = 0; p < np; p++) {
            if (rho[p] > cut) {
                const double w = wt[p];
                vol += (double)w; /* api double accumulator */
                if (vol_atm && pt_atm) {
                    const int a = pt_atm[p];
                    if (a >= 0 && a < natm)
                        vol_atm[a] += w;
                }
            }
        }
    } else {
        const double *rho_b = rho + np;
        for (int64_t p = 0; p < np; p++) {
            if (rho[p] + rho_b[p] > cut) {
                const double w = wt[p];
                vol += (double)w; /* api double accumulator */
                if (vol_atm && pt_atm) {
                    const int a = pt_atm[p];
                    if (a >= 0 && a < natm)
                        vol_atm[a] += w;
                }
            }
        }
    }
    return vol;
}

double gdft_diel_rpa(const gdft_blas *blas, int64_t nao, int64_t nmo, int nspin, const int64_t *restrict nocc,
    const double *restrict mo, const double *restrict evals, const double *restrict iexp_re,
    const double *restrict iexp_im, double q_len, double volume, int natm, const int64_t *restrict ao_atm,
    double *restrict eps_atm) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    if (!blas || !nocc || !mo || !evals || !iexp_re || !iexp_im || nao <= 0 || nmo <= 0 || (nspin != 1 && nspin != 2)
        || q_len <= 0.0 || volume <= 0.0)
        return 0.0;
    const int do_atm = (eps_atm && ao_atm && natm > 0);
    const gdft_mark mark = gdft_arena_mark();
    double *chi_atm = do_atm ? gdft_take_zeros((size_t)natm * sizeof(double)) : NULL; /* api double accumulator */
    const double inv_q2 = 1.0 / (q_len * q_len); /* api double */
    const double spin_fac = (nspin == 1) ? (16.0 * M_PI) : (8.0 * M_PI); /* api double */
    double chi_tot = 0.0; /* api double accumulator */

    for (int s = 0; s < nspin; s++) {
        const int64_t no = nocc[s];
        const int64_t nv = nmo - no;
        if (no <= 0 || nv <= 0)
            continue;
        const double *cs = mo + (size_t)s * (size_t)(nao * nmo);
        const double *es = evals + (size_t)s * (size_t)nmo;

        double *c_occ = gdft_take((size_t)(nao * no) * sizeof(double));
        double *c_vir = gdft_take((size_t)(nao * nv) * sizeof(double));
        for (int64_t a = 0; a < nao; a++) {
            memcpy(c_occ + a * no, cs + a * nmo, (size_t)no * sizeof(double));
            memcpy(c_vir + a * nv, cs + a * nmo + no, (size_t)nv * sizeof(double));
        }

        /* T_re = M_re * C_occ, T_im = M_im * C_occ  (nao x no) */
        double *t_re = gdft_take((size_t)(nao * no) * sizeof(double));
        double *t_im = gdft_take((size_t)(nao * no) * sizeof(double));
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, no, nao, 1.0, iexp_re, nao, c_occ, no, 0.0, t_re, no);
        blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, no, nao, 1.0, iexp_im, nao, c_occ, no, 0.0, t_im, no);

        /* M_cv = C_vir^T * T  (nv x no) */
        double *m_re = gdft_take((size_t)(nv * no) * sizeof(double));
        double *m_im = gdft_take((size_t)(nv * no) * sizeof(double));
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, no, nao, 1.0, c_vir, nv, t_re, no, 0.0, m_re, no);
        blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, no, nao, 1.0, c_vir, nv, t_im, no, 0.0, m_im, no);

        double sum_s = 0.0; /* api double accumulator */
        for (int64_t c = 0; c < nv; c++) {
            const double ec = (double)es[no + c]; /* api double */
            const double *mr = m_re + c * no;
            const double *mi = m_im + c * no;
            for (int64_t v = 0; v < no; v++) {
                const double de = ec - (double)es[v] + 1.0e-10; /* api double */
                const double m2 = (double)mr[v] * (double)mr[v] + (double)mi[v] * (double)mi[v]; /* api double */
                sum_s += (m2 * inv_q2) / de;
            }
        }
        chi_tot += spin_fac * sum_s;

        if (do_atm) {
            /* Atom-decomposed contribution: chi_a = spin_fac * sum_{c,v} Re(m_{cv,a}^* m_{cv}) / (q^2 * de) */
            double *w_re = gdft_take((size_t)(nv * no) * sizeof(double));
            double *w_im = gdft_take((size_t)(nv * no) * sizeof(double));
            for (int64_t c = 0; c < nv; c++) {
                const double ec = (double)es[no + c]; /* api double */
                for (int64_t v = 0; v < no; v++) {
                    const double inv_d = (double)(inv_q2 / (ec - (double)es[v] + 1.0e-10));
                    w_re[c * no + v] = m_re[c * no + v] * inv_d;
                    w_im[c * no + v] = m_im[c * no + v] * inv_d;
                }
            }
            /* U_re = C_vir * W_re, U_im = C_vir * W_im (nao x no) -> sum_v (U_re*T_re + U_im*T_im) per AO! */
            double *u_re = gdft_take((size_t)(nao * no) * sizeof(double));
            double *u_im = gdft_take((size_t)(nao * no) * sizeof(double));
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, no, nv, 1.0, c_vir, nv, w_re, no, 0.0, u_re, no);
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, no, nv, 1.0, c_vir, nv, w_im, no, 0.0, u_im, no);
            for (int64_t a = 0; a < nao; a++) {
                const int64_t atm_id = ao_atm[a];
                if (atm_id < 0 || atm_id >= natm)
                    continue;
                double acc = 0.0; /* api double accumulator */
                const double *ur = u_re + a * no, *ui = u_im + a * no;
                const double *tr = t_re + a * no, *ti = t_im + a * no;
                for (int64_t v = 0; v < no; v++)
                    acc += (double)ur[v] * (double)tr[v] + (double)ui[v] * (double)ti[v];
                chi_atm[atm_id] += spin_fac * acc;
            }
        }
    }

    if (do_atm) {
        const double scale_a = (double)natm / volume; /* api double */
        for (int a = 0; a < natm; a++)
            eps_atm[a] = (double)(1.0 + chi_atm[a] * scale_a);
    }
    gdft_arena_free(mark);
    return 1.0 + chi_tot / volume;
}

double gdft_diel_sos(const gdft_blas *blas, int64_t nao, int64_t nmo, int nspin, const int64_t *restrict nocc,
    const double *restrict mo, const double *restrict evals, const double *restrict dip_ao, double volume,
    double *restrict alpha_out) {
    GDFT_SPAN_FN("analysis");
    GDFT_SPAN_N("nao", nao);
    if (!blas || !nocc || !mo || !evals || !dip_ao || nao <= 0 || nmo <= 0 || (nspin != 1 && nspin != 2)
        || volume <= 0.0)
        return 0.0;
    const gdft_mark mark = gdft_arena_mark();
    double alpha[9] = { 0 }; /* api double accumulator */
    const double spin_fac = (nspin == 1) ? 4.0 : 2.0; /* api double */
    const size_t nn = (size_t)(nao * nao);

    for (int s = 0; s < nspin; s++) {
        const int64_t no = nocc[s];
        const int64_t nv = nmo - no;
        if (no <= 0 || nv <= 0)
            continue;
        const double *cs = mo + (size_t)s * (size_t)(nao * nmo);
        const double *es = evals + (size_t)s * (size_t)nmo;
        double *c_occ = gdft_take((size_t)(nao * no) * sizeof(double));
        double *c_vir = gdft_take((size_t)(nao * nv) * sizeof(double));
        for (int64_t a = 0; a < nao; a++) {
            memcpy(c_occ + a * no, cs + a * nmo, (size_t)no * sizeof(double));
            memcpy(c_vir + a * nv, cs + a * nmo + no, (size_t)nv * sizeof(double));
        }
        double *tmp = gdft_take((size_t)(nao * no) * sizeof(double));
        double *dmo[3];
        for (int ax = 0; ax < 3; ax++) {
            dmo[ax] = gdft_take((size_t)(nv * no) * sizeof(double));
            blas->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, nao, no, nao, 1.0, dip_ao + (size_t)ax * nn, nao, c_occ, no,
                0.0, tmp, no);
            blas->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nv, no, nao, 1.0, c_vir, nv, tmp, no, 0.0, dmo[ax], no);
        }
        for (int ax = 0; ax < 3; ax++) {
            for (int bx = ax; bx < 3; bx++) {
                double sum = 0.0; /* api double accumulator */
                for (int64_t c = 0; c < nv; c++) {
                    const double ec = (double)es[no + c]; /* api double */
                    const double *ra = dmo[ax] + c * no;
                    const double *rb = dmo[bx] + c * no;
                    for (int64_t v = 0; v < no; v++) {
                        const double de = ec - (double)es[v] + 1.0e-10; /* api double */
                        sum += ((double)ra[v] * (double)rb[v]) / de;
                    }
                }
                alpha[ax * 3 + bx] += spin_fac * sum;
                if (bx != ax)
                    alpha[bx * 3 + ax] += spin_fac * sum;
            }
        }
    }
    if (alpha_out) {
        for (int i = 0; i < 9; i++)
            alpha_out[i] = (double)alpha[i];
    }
    const double alpha_iso = (alpha[0] + alpha[4] + alpha[8]) / 3.0; /* api double */
    gdft_arena_free(mark);
    return 1.0 + (4.0 * M_PI / volume) * alpha_iso;
}

double gdft_ddh_k_f(double rho) { /* api double */
    return rho > 0.0 ? cbrt(3.0 * M_PI * M_PI * rho) : 0.0;
}

double gdft_ddh_k_tf(double rho) { /* api double */
    return rho > 0.0 ? (2.0 / sqrt(M_PI)) * pow(3.0 * M_PI * M_PI * rho, 1.0 / 6.0) : 0.0;
}

double gdft_ddh_k_tf_tilde(double rho, double eps_inf, double b_bechstedt) { /* api double */
    const double es = eps_inf < 1.0 + 1.0e-10 ? 1.0 + 1.0e-10 : eps_inf; /* api double */
    const double b = b_bechstedt > 0.0 ? b_bechstedt : 1.563; /* api double */
    return gdft_ddh_k_tf(rho) * sqrt((1.0 / b) * (1.0 + 1.0 / (es - 1.0)));
}

double gdft_ddh_omega_x(double rho, double eps_inf, double b_bechstedt) { /* api double */
    return (2.0 / 3.0) * gdft_ddh_k_tf_tilde(rho, eps_inf, b_bechstedt);
}

double gdft_ddh_f_screened_slater(double x) { /* api double */
    if (x <= 1.0e-12)
        return 1.0;
    const double x2 = x * x; /* api double */
    const double lg = log(1.0 + 4.0 / x2); /* api double */
    return 1.0 - (1.0 / 6.0) * x2 - (4.0 / 3.0) * x * atan(2.0 / x) + 0.5 * x2 * lg + (1.0 / 24.0) * x2 * x2 * lg;
}

double gdft_ddh_g_screened_slater(double x) { /* api double */
    if (x <= 1.0e-12)
        return 1.0;
    const double x2 = x * x; /* api double */
    const double x4 = x2 * x2; /* api double */
    const double x6 = x4 * x2; /* api double */
    const double x8 = x4 * x4; /* api double */
    return (4.0 / 4032.0) * (1008.0 - 320.0 * x2 - 6.0 * x4 + 3.0 * x6) - (32.0 / 21.0) * x * atan(2.0 / x)
        + (4.0 / 5376.0) * (896.0 * x2 + 112.0 * x4 - x8) * log(1.0 + 4.0 / x2);
}

double gdft_ddh_coh_potential(double rho, double eps_inf, double b_bechstedt) { /* api double */
    if (rho <= 0.0)
        return 0.0;
    const double es = eps_inf < 1.0 + 1.0e-10 ? 1.0 + 1.0e-10 : eps_inf; /* api double */
    const double b = b_bechstedt > 0.0 ? b_bechstedt : 1.563; /* api double */
    const double gam = sqrt((1.0 - 1.0 / es) / b) * pow(3.0 / M_PI, 1.0 / 6.0); /* api double */
    return -gam * pow(rho, 1.0 / 6.0);
}

double gdft_ddh_coh_energy(double rho, double eps_inf, double b_bechstedt) { /* api double */
    if (rho <= 0.0)
        return 0.0;
    const double es = eps_inf < 1.0 + 1.0e-10 ? 1.0 + 1.0e-10 : eps_inf; /* api double */
    const double b = b_bechstedt > 0.0 ? b_bechstedt : 1.563; /* api double */
    const double gam = sqrt((1.0 - 1.0 / es) / b) * pow(3.0 / M_PI, 1.0 / 6.0); /* api double */
    return -(6.0 / 7.0) * gam * pow(rho, 7.0 / 6.0);
}

double gdft_ddh_coh_mod(double rho, double eps_inf, double b_bechstedt) { /* api double */
    if (rho <= 0.0)
        return 1.0;
    const double es = eps_inf < 1.0 + 1.0e-10 ? 1.0 + 1.0e-10 : eps_inf; /* api double */
    const double b = b_bechstedt > 0.0 ? b_bechstedt : 1.563; /* api double */
    const double kf = gdft_ddh_k_f(rho); /* api double */
    const double ktf = gdft_ddh_k_tf(rho); /* api double */
    return 1.0 / sqrt(1.0 + (ktf / (b * kf)) * sqrt(3.0 * es / (es - 1.0)));
}

int gdft_ddh_params(gdft_ddh_kind kind, double eps_inf, double rho_bar, double b_bechstedt,
    gdft_ddh_param *restrict out) {
    if (!out || kind <= GDFT_DDH_NONE || kind > GDFT_DDH_DDFT_VWN)
        return -1;
    memset(out, 0, sizeof(*out));
    const double es = eps_inf < 1.0 + 1.0e-10 ? 1.0 + 1.0e-10 : eps_inf; /* api double */
    const double inv_e = 1.0 / es; /* api double */
    const double one_m = 1.0 - inv_e; /* api double */
    const double sq_m = sqrt(one_m); /* api double */
    const double b_def = (kind == GDFT_DDH_DS_SVWN || kind == GDFT_DDH_DS_EX_VWN || kind == GDFT_DDH_DS_EX_LYP) ? 2.5 : 1.563; /* api double */
    const double b = b_bechstedt > 0.0 ? b_bechstedt : b_def; /* api double */

    out->k_f = gdft_ddh_k_f(rho_bar);
    out->k_tf = gdft_ddh_k_tf(rho_bar);
    out->k_tf_tilde = gdft_ddh_k_tf_tilde(rho_bar, es, b);
    out->f_scr = (out->k_f > 0.0) ? gdft_ddh_f_screened_slater(out->k_tf_tilde / out->k_f) : 1.0;

    switch (kind) {
    case GDFT_DDH_SVWN:
        out->hyb_x = inv_e;
        out->w_slater = (double)one_m;
        out->w_vwn = (double)sq_m;
        break;
    case GDFT_DDH_BLYP:
        out->hyb_x = inv_e;
        out->w_b88 = (double)one_m;
        out->w_lyp = (double)sq_m;
        break;
    case GDFT_DDH_DS_SVWN:
        out->hyb_x = inv_e;
        out->w_slater = (double)(out->f_scr * one_m);
        out->w_vwn = (double)sq_m;
        break;
    case GDFT_DDH_DS_EX_VWN:
        /* a0 * (1/r) + a_sr * erfc(w r)/r = (a0 + a_sr)*(1/r) - a_sr * erf(w r)/r */
        out->hyb_x = 1.0;
        out->hyb_lr = -one_m;
        out->omega = gdft_ddh_omega_x(rho_bar, es, b);
        out->w_vwn = (double)sq_m;
        break;
    case GDFT_DDH_DS_EX_LYP:
        out->hyb_x = 1.0;
        out->hyb_lr = -one_m;
        out->omega = gdft_ddh_omega_x(rho_bar, es, b);
        out->w_lyp = (double)sq_m;
        break;
    case GDFT_DDH_DDFT_VWN: {
        const double slater_ratio = (1.0 / 3.0) * one_m; /* api double */
        const double a_sr = one_m * (1.0 - slater_ratio); /* api double */
        out->hyb_x = inv_e + a_sr;
        out->hyb_lr = -a_sr;
        out->omega = (2.0 / 3.0) * sqrt(1.0 + 1.0 / (es - 1.0));
        out->w_slater = (double)(one_m * slater_ratio);
        out->w_vwn = (double)sq_m;
        break;
    }
    default:
        return -1;
    }
    return 0;
}
