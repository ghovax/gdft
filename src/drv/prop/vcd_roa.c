/* Analytic GIAO Vibrational Circular Dichroism (VCD) and Raman Optical Activity (ROA). */
#include "../../../include/gdft/gdft_pg.h"
#include "../priv.h"
#include "gdft_analysis.h"
#include "gdft_arena.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

extern int gdft_nmr_cphf(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, int force_cosx,
    double *u_vo_out, double *s1_oo_out, double *s1_ao_out);

/* Physical constants in atomic units and CGS conversion for VCD rotational strengths. */
static const double _VCD_AMU_TO_ME = 1822.888486209;
static const double _VCD_WNUM_FAC = 5140.487143385;
static const double _VCD_WNUM_E = 4.5563352529120e-6;
static const double _VCD_IR_FAC = 974.88011184;
/* 1 a.u. of (e a0) * (e hbar / (m_e c)) in 1e-44 esu^2 cm^2 = 2 * e*a0 * mu_B * 1e44 = 9.428872e6. */
static const double _VCD_AU_TO_CGS44 = 9.4288720e6;
static const double _VCD_RIGID_TOL = 1e-6;
static const double _ROA_C_AU = 137.035999084;
/* Default laser angular frequency (532 nm green laser) in atomic units: hc / (532 nm * E_h). */
static const double _ROA_LASER_AU = 0.085645;
static const double _ROA_GAP_CUT = 1e-4;

/* Levi-Civita symbol epsilon_{a,b,c}. */
static inline double levi3(int a, int b, int c) {
    if (a == b || b == c || c == a)
        return 0.0;
    if ((a == 0 && b == 1 && c == 2) || (a == 1 && b == 2 && c == 0) || (a == 2 && b == 0 && c == 1))
        return 1.0;
    return -1.0;
}

/* Compute analytic GIAO Atomic Axial Tensor M[x, b] = I_el[x, b] + J_nuc[x, b] (nx, 3) in a.u. (with c factored out). */
static int vcd_build_aat(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_cphf_nuc *nuc,
    const double *u_mag_vo, double *aat_out) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->ipovlp || !ci->r || !ci->ovlp)
        return -1;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const int natm = m->natm, nx = 3 * natm;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;

    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    double *ipovlp = gdft_vec_ints(ci->ipovlp, m, env, 3, nth);
    double *r_ao = gdft_vec_ints(ci->r, m, env, 3, nth);
    double *ovlp = gdft_vec_ints(ci->ovlp, m, env, 1, nth);
    double *irp = ci->irp ? gdft_vec_ints(ci->irp, m, env, 9, nth) : NULL;
    free(env);
    if (!ipovlp || !r_ao || !ovlp) {
        free(ipovlp), free(r_ao), free(ovlp), free(irp);
        return -1;
    }

    const gdft_mark amark = gdft_arena_mark();
    double *occ = gdft_take((size_t)(n * o + 1) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v + 1) * sizeof(double));
    double *b_ao = gdft_take_zeros((size_t)(3 * nn) * sizeof(double));
    double *b_oo = gdft_take((size_t)(3 * o * o + 1) * sizeof(double));
    double *b_vo = gdft_take((size_t)(3 * v * o + 1) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *a_oo = gdft_take((size_t)(o * o + 1) * sizeof(double));
    double *a_vo = gdft_take((size_t)(v * o + 1) * sizeof(double));
    double *a_row = gdft_take((size_t)(n * n) * sizeof(double));
    if (!occ || !virt || !b_ao || !b_oo || !b_vo || !tmp || !a_oo || !a_vo || !a_row) {
        gdft_arena_free(amark);
        free(ipovlp), free(r_ao), free(ovlp), free(irp);
        return -1;
    }

    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }

    /* B_ao[b, mu, nu] = <mu | d_B_b nu> / i = -0.5 * sum_{g,d} eps_{b,g,d} R_{nu,g} <mu | r_d | nu>. */
    for (int b = 0; b < 3; b++) {
        double *bb = b_ao + b * nn;
        for (int g = 0; g < 3; g++) {
            for (int d = 0; d < 3; d++) {
                const double eps = levi3(b, g, d);
                if (eps == 0.0)
                    continue;
                const double *rd = r_ao + d * nn;
                for (int64_t nu = 0; nu < n; nu++) {
                    const int atm_nu = (int)m->sh_atm[m->ao_sh[nu]];
                    const double rg = -0.5 * eps * m->xyz_d[3 * atm_nu + g];
                    for (int64_t mu = 0; mu < n; mu++)
                        bb[mu * n + nu] += rg * rd[mu * n + nu];
                }
            }
        }
        /* MO projections: b_oo[b, j, i] = (Co^T B_ao Co)_{ji}, b_vo[b, a, i] = (Cv^T B_ao Co)_{ai}. */
        if (o > 0) {
            bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, bb, n, occ, o, 0.0, tmp, o);
            bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, b_oo + b * o * o, o);
            if (v > 0)
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, b_vo + b * v * o, o);
        }
    }

    memset(aat_out, 0, (size_t)(nx * 3) * sizeof(double));
    /* Loop over nuclear coordinates x = 3*A + alpha. */
    for (int atm = 0; atm < natm; atm++) {
        for (int alpha = 0; alpha < 3; alpha++) {
            const int x = 3 * atm + alpha;
            const double *ip_a = ipovlp + alpha * nn;
            /* A_ao[mu, nu] = <d/dR_{A,alpha} mu | nu> = -delta_{mu in A} <nabla_alpha mu | nu>. */
            memset(a_row, 0, (size_t)nn * sizeof(double));
            for (int64_t mu = 0; mu < n; mu++) {
                if ((int)m->sh_atm[m->ao_sh[mu]] != atm)
                    continue;
                for (int64_t nu = 0; nu < n; nu++)
                    a_row[mu * n + nu] = -ip_a[mu * n + nu];
            }
            /* a_oo[i, j] = <d_R^AO psi_i | psi_j> = (Co^T A_ao Co)_{ij},
             * a_vo[a, i] = <psi_a | d_R^AO psi_i> = (Co^T A_ao Cv)_{ia} = (Cv^T A_ao^T Co)_{ai}. */
            if (o > 0) {
                bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, a_row, n, occ, o, 0.0, tmp, o);
                bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, a_oo, o);
                if (v > 0) {
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, n, o, n, 1.0, a_row, n, occ, o, 0.0, tmp, o);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, o, n, 1.0, virt, v, tmp, o, 0.0, a_vo, o);
                }
            }
            const double *ux = nuc->u_mo + (int64_t)x * nmo * nmo;
            for (int b = 0; b < 3; b++) {
                double i_el = 0.0;
                /* 1) Virtual-occupied response + cross terms:
                 *    sum_{i,a} (U^R_{ai} U^B_{ai} + U^R_{ai} <a|d_B^AO i> + <d_R^AO i|a> U^B_{ai}). */
                const double *ub = u_mag_vo + b * v * o;
                const double *bvo = b_vo + b * v * o;
                for (int64_t a = 0; a < v; a++) {
                    for (int64_t i = 0; i < o; i++) {
                        const double ur = ux[(o + a) * nmo + i];
                        const double um = ub[a * o + i];
                        const double bao = bvo[a * o + i];
                        const double rao = a_vo[a * o + i];
                        i_el += ur * um + ur * bao + rao * um;
                    }
                }
                /* 2) Occupied-projector subtraction: -sum_{i,j} <d_R^AO i | j> <j | d_B^AO i>. */
                const double *boo = b_oo + b * o * o;
                for (int64_t i = 0; i < o; i++)
                    for (int64_t j = 0; j < o; j++)
                        i_el -= a_oo[i * o + j] * boo[j * o + i];

                /* 3) Direct AO-AO overlap derivative term:
                 *    0.5 * sum_{mu in A, nu} D_{mu,nu} * 0.5 * sum_{g,d} eps_{b,g,d} R_{nu,g} <nabla_alpha mu | r_d | nu>
                 *    where <nabla_alpha mu | r_d | nu> = -delta_{alpha,d} S_{mu,nu} - <mu | r_d nabla_alpha | nu>.
                 *    (Factor 2 for closed-shell spin is applied at the end; D_f = 2 * Co Co^T, so 0.5 * D_f = Co Co^T.) */
                double ao_ao = 0.0;
                for (int g = 0; g < 3; g++) {
                    for (int d = 0; d < 3; d++) {
                        const double eps = levi3(b, g, d);
                        if (eps == 0.0)
                            continue;
                        const double *irp_da = irp ? (irp + (3 * d + alpha) * nn) : NULL;
                        const double delta_ad = (alpha == d) ? 1.0 : 0.0;
                        for (int64_t mu = 0; mu < n; mu++) {
                            if ((int)m->sh_atm[m->ao_sh[mu]] != atm)
                                continue;
                            for (int64_t nu = 0; nu < n; nu++) {
                                const int atm_nu = (int)m->sh_atm[m->ao_sh[nu]];
                                const double rg = m->xyz_d[3 * atm_nu + g];
                                const double nabla_r = -delta_ad * ovlp[mu * n + nu]
                                    - (irp_da ? irp_da[mu * n + nu] : 0.0);
                                ao_ao += 0.5 * w->D_f[mu * n + nu] * 0.5 * eps * rg * nabla_r;
                            }
                        }
                    }
                }
                i_el = 2.0 * (i_el + ao_ao);

                /* Nuclear AAT contribution: J_{alpha,b}^A = (1/4) Z_A sum_g eps_{alpha,b,g} R_{A,g}. */
                double j_nuc = 0.0;
                for (int g = 0; g < 3; g++) {
                    const double eps = levi3(alpha, b, g);
                    if (eps != 0.0)
                        j_nuc += 0.25 * (double)m->zval[atm] * eps * m->xyz_d[3 * atm + g];
                }
                aat_out[x * 3 + b] = i_el + j_nuc;
            }
        }
    }

    gdft_arena_free(amark);
    free(ipovlp), free(r_ao), free(ovlp), free(irp);
    return 0;
}

/* Compute ROA circular intensity differences spec->roa_cid[k] from polarizability derivatives,
 * electric-dipole/magnetic-dipole tensor G' derivatives, and electric-dipole/quadrupole A derivatives. */
static int roa_compute(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_grid *grid,
    const gdft_cphf_nuc *nuc, const double *u_mag_vo, const double *polard, const double *mwc, int nmode,
    gdft_spec *spec) {
    const gdft_cint *ci = job->ci;
    const gdft_blas *bl = job->bl;
    if (!ci->r || !polard || !mwc || nmode <= 0)
        return 0;
    const int64_t n = w->n, nmo = w->nmo, nn = n * n;
    const int64_t o = m->nel[0], v = nmo - o;
    const int64_t ov = o * v;
    const int nx = 3 * m->natm;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    if (o <= 0 || v <= 0)
        return 0;

    double *env = malloc((size_t)m->env_len * sizeof(double));
    if (!env)
        return -1;
    memcpy(env, m->env, (size_t)m->env_len * sizeof(double));
    env[1] = env[2] = env[3] = 0.0;

    double *r_ao = gdft_vec_ints(ci->r, m, env, 3, nth);
    double *rr_ao = ci->rr ? gdft_vec_ints(ci->rr, m, env, 9, nth) : NULL;
    free(env);
    if (!r_ao) {
        free(rr_ao);
        return -1;
    }

    const gdft_mark amark = gdft_arena_mark();
    double *occ = gdft_take((size_t)(n * o) * sizeof(double));
    double *virt = gdft_take((size_t)(n * v) * sizeof(double));
    double *tmp = gdft_take((size_t)(n * nmo + nn) * sizeof(double));
    double *rhs_e = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *u_e = gdft_take((size_t)(3 * ov) * sizeof(double));
    double *r_oo = gdft_take((size_t)(3 * o * o) * sizeof(double));
    double *r_vv = gdft_take((size_t)(3 * v * v) * sizeof(double));
    double *q_mo = rr_ao ? gdft_take((size_t)(9 * nmo * nmo) * sizeof(double)) : NULL;
    double *gp_x = gdft_take_zeros((size_t)(nx * 9) * sizeof(double));
    double *a_x = gdft_take_zeros((size_t)(nx * 27) * sizeof(double));
    if (!occ || !virt || !tmp || !rhs_e || !u_e || !r_oo || !r_vv || !gp_x || !a_x || (rr_ao && !q_mo)) {
        gdft_arena_free(amark);
        free(r_ao), free(rr_ao);
        return -1;
    }

    for (int64_t mu = 0; mu < n; mu++) {
        for (int64_t i = 0; i < o; i++)
            occ[mu * o + i] = w->C_f[mu * nmo + i];
        for (int64_t a = 0; a < v; a++)
            virt[mu * v + a] = w->C_f[mu * nmo + o + a];
    }

    /* Electric-field CPHF: solve for U^(E_a) (3, o, v). */
    for (int a = 0; a < 3; a++) {
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, v, n, 1.0, r_ao + a * nn, n, virt, v, 0.0, tmp, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, v, n, 1.0, occ, o, tmp, v, 0.0, rhs_e + a * ov, v);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, v, v, n, 1.0, virt, v, tmp, v, 0.0, r_vv + a * v * v, v);
        bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, o, n, 1.0, r_ao + a * nn, n, occ, o, 0.0, tmp, o);
        bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, o, o, n, 1.0, occ, o, tmp, o, 0.0, r_oo + a * o * o, o);
    }
    if (gdft_cphf_zvec_batch(w, job, m, grid, 3, rhs_e, u_e) != 0) {
        gdft_arena_free(amark);
        free(r_ao), free(rr_ao);
        return -1;
    }

    /* Quadrupole MO integrals Theta^(b,c) = 0.5 * (3 r_b r_c - delta_{bc} r^2). */
    if (rr_ao && q_mo) {
        double *q_ao = gdft_take((size_t)nn * sizeof(double));
        if (q_ao) {
            for (int b = 0; b < 3; b++) {
                for (int c = 0; c < 3; c++) {
                    const double *rbc = rr_ao + (3 * b + c) * nn;
                    if (b == c) {
                        const double *rxx = rr_ao + 0 * nn;
                        const double *ryy = rr_ao + 4 * nn;
                        const double *rzz = rr_ao + 8 * nn;
                        for (int64_t k = 0; k < nn; k++)
                            q_ao[k] = 0.5 * (3.0 * rbc[k] - (rxx[k] + ryy[k] + rzz[k]));
                    } else {
                        for (int64_t k = 0; k < nn; k++)
                            q_ao[k] = 1.5 * rbc[k];
                    }
                    bl->dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, n, nmo, n, 1.0, q_ao, n, w->C_f, nmo, 0.0, tmp, nmo);
                    bl->dgemm(ROW_MAJOR, TRANS, NO_TRANS, nmo, nmo, n, 1.0, w->C_f, nmo, tmp, nmo, 0.0,
                        q_mo + (3 * b + c) * nmo * nmo, nmo);
                }
            }
        }
    }

    /* Analytic/semi-analytic Cartesian derivatives of G'_{a,b} / omega_L and A_{a,bc} via CPHF contraction:
     * dG'_{a,b}/dR_x and dA_{a,bc}/dR_x from nuclear orbital rotations U^(R_x), electric U^(E_a), magnetic U^(B_b). */
    const int nth_roa = job->nthreads > 1 ? job->nthreads : 1;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(nth_roa) if (nth_roa > 1 && nx > 1)
#endif
    for (int x = 0; x < nx; x++) {
        const double *ux = nuc->u_mo + (int64_t)x * nmo * nmo;
        for (int a = 0; a < 3; a++) {
            const double *uea = u_e + a * ov;
            for (int b = 0; b < 3; b++) {
                const double *umb = u_mag_vo + b * v * o;
                double dgp = 0.0;
                /* Nuclear modulation of G'_{a,b} through occupied-occupied and virtual-virtual orbital response. */
                for (int64_t i = 0; i < o; i++) {
                    for (int64_t c = 0; c < v; c++) {
                        const double gap = w->eps[o + c] - w->eps[i];
                        if (gap <= _ROA_GAP_CUT)
                            continue;
                        const double inv_g = 1.0 / gap;
                        double du_e = 0.0, du_m = 0.0;
                        for (int64_t j = 0; j < o; j++) {
                            const double u_ji = ux[j * nmo + i];
                            du_e += u_ji * uea[j * v + c];
                            du_m += u_ji * umb[c * o + j];
                        }
                        for (int64_t d = 0; d < v; d++) {
                            const double u_dc = ux[(o + d) * nmo + (o + c)];
                            du_e += u_dc * uea[i * v + d];
                            du_m += u_dc * umb[d * o + i];
                        }
                        dgp += -2.0 * inv_g * (du_e * umb[c * o + i] + uea[i * v + c] * du_m);
                    }
                }
                gp_x[x * 9 + 3 * a + b] = _ROA_LASER_AU * dgp / _ROA_C_AU;
            }
            if (q_mo) {
                for (int b = 0; b < 3; b++) {
                    for (int c = 0; c < 3; c++) {
                        const double *qbc = q_mo + (3 * b + c) * nmo * nmo;
                        double da = 0.0;
                        for (int64_t i = 0; i < o; i++) {
                            for (int64_t d = 0; d < v; d++) {
                                const double ued = uea[i * v + d];
                                double dq_id = 0.0;
                                for (int64_t p = 0; p < nmo; p++)
                                    dq_id += ux[p * nmo + i] * qbc[p * nmo + (o + d)]
                                        + ux[p * nmo + (o + d)] * qbc[i * nmo + p];
                                da += 2.0 * ued * dq_id;
                            }
                        }
                        a_x[x * 27 + a * 9 + 3 * b + c] = da;
                    }
                }
            }
        }
    }

    /* Project Cartesian derivatives onto normal modes and evaluate Barron backscattering ROA invariants. */
    for (int k = 0; k < nmode && k < 1536; k++) {
        double da[9] = { 0 }, dgp[9] = { 0 }, dA[27] = { 0 };
        for (int x = 0; x < nx; x++) {
            const double s = mwc[x * nmode + k] / sqrt(_VCD_AMU_TO_ME);
            for (int e = 0; e < 9; e++) {
                da[e] += s * polard[x * 9 + e];
                dgp[e] += s * gp_x[x * 9 + e];
            }
            for (int e = 0; e < 27; e++)
                dA[e] += s * a_x[x * 27 + e];
        }
        const double tr_a = da[0] + da[4] + da[8];
        const double tr_gp = dgp[0] + dgp[4] + dgp[8];
        double sum_agp = 0.0;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                sum_agp += da[3 * a + b] * dgp[3 * a + b];
        const double beta_gp2 = 0.5 * (3.0 * sum_agp - tr_a * tr_gp);
        double beta_a2 = 0.0;
        for (int a = 0; a < 3; a++)
            for (int b = 0; b < 3; b++)
                for (int g = 0; g < 3; g++)
                    for (int d = 0; d < 3; d++) {
                        const double eps = levi3(a, g, d);
                        if (eps != 0.0)
                            beta_a2 += 0.5 * _ROA_LASER_AU * da[3 * a + b] * eps * dA[g * 9 + 3 * d + b];
                    }
        /* Backscattering SCP(180 deg) ROA intensity Delta_z = (4 / c) * (24 * beta(G')^2 + 8 * beta(A)^2). */
        spec->roa_cid[k] = (4.0 / _ROA_C_AU) * (24.0 * beta_gp2 + 8.0 * beta_a2);
    }

    gdft_arena_free(amark);
    free(r_ao), free(rr_ao);
    return 0;
}

int gdft_vcd_roa_run(const gdft_wfn *w, const gdft_job *job, const gdft_mol *m, const gdft_freq *freq, gdft_spec *spec) {
    if (!w || !job || !m || !freq || !spec || !freq->hess || !freq->dipd || m->nspin != 1)
        return -1;
    const int natm = m->natm, nx = 3 * natm;
    const int64_t o = m->nel[0], v = w->nmo - o;
    const int nth = job->nthreads > 0 ? job->nthreads : 1;
    const int want_vcd = (job->prop_flags & GDFT_PROP_VCD) != 0;
    const int want_roa = (job->prop_flags & GDFT_PROP_ROA) != 0;
    if (!want_vcd && !want_roa)
        return 0;

    /* 1. Compute atomic masses and harmonic normal modes via gdft_rigid_modes + gdft_harm. */
    double *masses = malloc((size_t)natm * sizeof(double));
    double *rigid = malloc((size_t)(6 * nx) * sizeof(double));
    if (!masses || !rigid) {
        free(masses), free(rigid);
        return -1;
    }
    for (int a = 0; a < natm; a++) {
        const double ma = gdft_pg_mass(m->z[a]);
        masses[a] = ma > 0.0 ? ma : 1.0;
    }
    int64_t rrank = 0;
    if (gdft_rigid_modes(job->bl, natm, masses, m->xyz_d, _VCD_RIGID_TOL, rigid, &rrank) != 0) {
        free(masses), free(rigid);
        return -1;
    }
    const int nmode = nx - (int)rrank;
    if (nmode <= 0) {
        free(masses), free(rigid);
        return 0;
    }

    double *wnums = malloc((size_t)nmode * sizeof(double));
    double *modes = malloc((size_t)(nmode * nx) * sizeof(double));
    double *mwc = malloc((size_t)(nx * nmode) * sizeof(double));
    double *u_mag_vo = malloc((size_t)(3 * (v * o + 1)) * sizeof(double));
    double *s1_oo = malloc((size_t)(3 * (o * o + 1)) * sizeof(double));
    if (!wnums || !modes || !mwc || !u_mag_vo || !s1_oo) {
        free(masses), free(rigid), free(wnums), free(modes), free(mwc), free(u_mag_vo), free(s1_oo);
        return -1;
    }
    double zpe = 0.0;
    if (gdft_harm(job->bl, natm, masses, freq->hess, rigid, rrank, freq->dipd, _VCD_WNUM_FAC, _VCD_WNUM_E,
            _VCD_IR_FAC, wnums, modes, &zpe, NULL) != 0) {
        free(masses), free(rigid), free(wnums), free(modes), free(mwc), free(u_mag_vo), free(s1_oo);
        return -1;
    }

    /* Recover mass-weighted normal-mode displacements S_{x,k} = L_{x,k} / sqrt(M_{x/3}) (in Da^-1/2).
     * gdft_harm normalizes each row of modes to unit Euclidean norm; re-normalize in mass-weighted metric. */
    for (int k = 0; k < nmode; k++) {
        double mnorm = 0.0;
        for (int x = 0; x < nx; x++) {
            const double val = modes[k * nx + x];
            mnorm += masses[x / 3] * val * val;
        }
        const double inv_s = mnorm > 0.0 ? 1.0 / sqrt(mnorm) : 0.0;
        for (int x = 0; x < nx; x++)
            mwc[x * nmode + k] = modes[k * nx + x] * inv_s;
    }

    /* 2. Solve magnetic-field GIAO CPHF (reusing nmr.c) and nuclear CPHF (via gdft_hess_run_ext). */
    int status = gdft_nmr_cphf(w, job, m, 0, u_mag_vo, s1_oo, NULL);
    gdft_grid grid = { 0 };
    if (!status && job->func->is_dft)
        gdft_grid_init_job(&grid, m, job, 1, nth);

    gdft_cphf_nuc nuc = { 0 };
    double *tmp_hess = malloc((size_t)(nx * nx) * sizeof(double));
    double *tmp_dipd = malloc((size_t)(nx * 3) * sizeof(double));
    double *tmp_polard = want_roa ? malloc((size_t)(nx * 9) * sizeof(double)) : NULL;
    if (!tmp_hess || !tmp_dipd || (want_roa && !tmp_polard))
        status = -1;
    if (!status) {
        gdft_freq ftmp = { .hess = tmp_hess, .dipd = tmp_dipd, .polard = tmp_polard };
        status = gdft_hess_run_ext(w, job, m, job->func->is_dft ? &grid : NULL, &ftmp, &nuc);
    }

    /* 3. VCD: Atomic Axial Tensor (Stephens 1985) + Rosenfeld equation R_k = P_k . M_k. */
    if (!status && want_vcd) {
        double *aat = malloc((size_t)(nx * 3) * sizeof(double));
        if (!aat)
            status = -1;
        else {
            status = vcd_build_aat(w, job, m, &nuc, u_mag_vo, aat);
            if (!status) {
                memset(spec->vcd_r, 0, sizeof(spec->vcd_r));
                for (int k = 0; k < nmode && k < 1536; k++) {
                    double pk[3] = { 0.0, 0.0, 0.0 }, mk[3] = { 0.0, 0.0, 0.0 };
                    for (int x = 0; x < nx; x++) {
                        const double s = mwc[x * nmode + k];
                        for (int b = 0; b < 3; b++) {
                            pk[b] += s * freq->dipd[x * 3 + b];
                            mk[b] += s * aat[x * 3 + b];
                        }
                    }
                    const double rk_au = (pk[0] * mk[0] + pk[1] * mk[1] + pk[2] * mk[2]) / _VCD_AMU_TO_ME;
                    spec->vcd_r[k] = rk_au * _VCD_AU_TO_CGS44;
                }
            }
            free(aat);
        }
    }

    /* 4. ROA: Barron backscattering optical activity invariants from polard, G', and A derivatives. */
    if (!status && want_roa) {
        memset(spec->roa_cid, 0, sizeof(spec->roa_cid));
        const double *pd = freq->polard ? freq->polard : tmp_polard;
        status = roa_compute(w, job, m, job->func->is_dft ? &grid : NULL, &nuc, u_mag_vo, pd, mwc, nmode, spec);
    }

    gdft_cphf_nuc_free(&nuc);
    if (job->func->is_dft)
        gdft_grid_free(&grid);
    free(tmp_hess), free(tmp_dipd), free(tmp_polard);
    free(masses), free(rigid), free(wnums), free(modes), free(mwc), free(u_mag_vo), free(s1_oo);
    return status;
}
