#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static void t_diel_iexp_and_rpa(const gdft_blas *bl) {
    /* Minimal 2-atom H2-like s+p+d test using libcint table layout directly in memory */
    int atm[2 * 6] = { 0 };
    int bas[4 * 8] = { 0 };
    double env[64] = { 0 };
    /* Coordinates at (0,0,0) and (0,0,1.4) bohr */
    atm[0 * 6 + 0] = 1;
    atm[0 * 6 + 1] = 20;
    atm[1 * 6 + 0] = 1;
    atm[1 * 6 + 1] = 23;
    env[20] = 0.0;
    env[21] = 0.0;
    env[22] = 0.0;
    env[23] = 0.0;
    env[24] = 0.0;
    env[25] = 1.4;

    /* Normalized primitive GTOs: CINTgto_norm(l, a) = sqrt((2a)^(l+1.5) * 2 / Gamma(l+1.5)) * sqrt(4pi/(2l+1)) for l<=1 */
    const double a_s = 0.5, a_p = 0.4, a_d = 0.6;
    const double c_s = pow(2.0 * a_s / M_PI, 0.75) * sqrt(4.0 * M_PI); /* libcint s */
    const double c_p = pow(2.0 * a_p / M_PI, 0.75) * sqrt(4.0 * a_p) * sqrt(4.0 * M_PI / 3.0); /* libcint p */
    const double c_d = pow(2.0 * a_d / M_PI, 0.75) * (4.0 * a_d / sqrt(3.0)) * sqrt(4.0 * M_PI / 5.0); /* libcint d */

    env[30] = a_s;
    env[31] = c_s;
    env[32] = a_p;
    env[33] = c_p;
    env[34] = a_d;
    env[35] = c_d;

    /* Shell 0: atom 0, s */
    bas[0 * 8 + 0] = 0;
    bas[0 * 8 + 1] = 0;
    bas[0 * 8 + 2] = 1;
    bas[0 * 8 + 3] = 1;
    bas[0 * 8 + 5] = 30;
    bas[0 * 8 + 6] = 31;
    /* Shell 1: atom 1, s */
    bas[1 * 8 + 0] = 1;
    bas[1 * 8 + 1] = 0;
    bas[1 * 8 + 2] = 1;
    bas[1 * 8 + 3] = 1;
    bas[1 * 8 + 5] = 30;
    bas[1 * 8 + 6] = 31;
    /* Shell 2: atom 0, p */
    bas[2 * 8 + 0] = 0;
    bas[2 * 8 + 1] = 1;
    bas[2 * 8 + 2] = 1;
    bas[2 * 8 + 3] = 1;
    bas[2 * 8 + 5] = 32;
    bas[2 * 8 + 6] = 33;
    /* Shell 3: atom 1, d */
    bas[3 * 8 + 0] = 1;
    bas[3 * 8 + 1] = 2;
    bas[3 * 8 + 2] = 1;
    bas[3 * 8 + 3] = 1;
    bas[3 * 8 + 5] = 34;
    bas[3 * 8 + 6] = 35;

    const int64_t ao_offs[5] = { 0, 1, 2, 5, 10 };
    const int64_t nao = 10;
    double re0[100], im0[100], req[100], imq[100];
    const double q0[3] = { 0.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_diel_iexp(atm, 2, bas, 4, env, ao_offs, q0, 2, re0, im0), 0);

    /* At q = 0: diagonal overlaps of unit-normalized s, p, d must equal 1.0, imag == 0 */
    for (int i = 0; i < nao; i++) {
        ASSERT_NEAR(re0[i * nao + i], 1.0, 1e-5);
        ASSERT_NEAR(im0[i * nao + i], 0.0, 1e-6);
    }
    /* Exact s-s overlap: exp(-0.5 * a_s * R^2) = exp(-0.25 * 1.96) */
    const double s01_exact = (double)exp(-0.5 * a_s * 1.4 * 1.4);
    ASSERT_NEAR(re0[0 * nao + 1], s01_exact, 1e-5);
    ASSERT_NEAR(re0[1 * nao + 0], s01_exact, 1e-5);

    /* Small-q dipole Taylor check: Im<s_1 | exp(i q z) | s_1> / q -> z_1 = 1.4 */
    const double qz[3] = { 0.0, 0.0, 1.0e-3 };
    ASSERT_EQ(gdft_diel_iexp(atm, 2, bas, 4, env, ao_offs, qz, 2, req, imq), 0);
    ASSERT_NEAR(imq[1 * nao + 1] / 1.0e-3, 1.4, 1e-4);
    /* Symmetry check */
    for (int i = 0; i < nao; i++) {
        for (int j = 0; j < nao; j++) {
            ASSERT_NEAR(req[i * nao + j], req[j * nao + i], 1e-6);
            ASSERT_NEAR(imq[i * nao + j], imq[j * nao + i], 1e-6);
        }
    }

    /* RPA dielectric function: verify RHF vs UHF spin consistency and atom-sum identity */
    const double s12 = re0[0 * nao + 1];
    const double c_g = 1.0 / sqrt(2.0 * (1.0 + s12));
    const double c_u = 1.0 / sqrt(2.0 * (1.0 - s12));
    /* 2-AO H2 minimal basis */
    double re2[4] = { req[0], req[1], req[nao], req[nao + 1] };
    double im2[4] = { imq[0], imq[1], imq[nao], imq[nao + 1] };
    double mo_r[4] = { c_g, c_u, c_g, -c_u };
    double evals_r[2] = { -0.6, 0.4 };
    int64_t nocc_r[1] = { 1 };
    int64_t ao_atm2[2] = { 0, 1 };
    double eps_atm[2] = { 0 };
    const double vol = 50.0;
    const double eps_r = gdft_diel_rpa(bl, 2, 2, 1, nocc_r, mo_r, evals_r, re2, im2, 1.0e-3, vol, 2, ao_atm2, eps_atm);
    ASSERT_TRUE(eps_r > 1.0);
    /* Atom-sum identity: mean(eps_atm) == eps_r */
    ASSERT_NEAR(0.5 * (eps_atm[0] + eps_atm[1]), eps_r, 1e-5);
    /* UHF with identical alpha/beta must match RHF identically */
    double mo_u[8];
    memcpy(mo_u, mo_r, sizeof(mo_r));
    memcpy(mo_u + 4, mo_r, sizeof(mo_r));
    double evals_u[4] = { -0.6, 0.4, -0.6, 0.4 };
    int64_t nocc_u[2] = { 1, 1 };
    const double eps_u = gdft_diel_rpa(bl, 2, 2, 2, nocc_u, mo_u, evals_u, re2, im2, 1.0e-3, vol, 2, ao_atm2, NULL);
    ASSERT_NEAR(eps_u, eps_r, 1e-5);

    /* Exact q -> 0 SOS dipole limit check against RPA at q = 1e-3 */
    /* <s0|z|s0> = 0, <s1|z|s1> = 1.4, <s0|z|s1> = 0.7 * s12 */
    double dip2[3 * 4] = { 0 };
    dip2[2 * 4 + 0] = 0.0;
    dip2[2 * 4 + 1] = 0.7 * s12;
    dip2[2 * 4 + 2] = 0.7 * s12;
    dip2[2 * 4 + 3] = 1.4;
    double alpha9[9] = { 0 };
    const double eps_sos = gdft_diel_sos(bl, 2, 2, 1, nocc_r, mo_r, evals_r, dip2, vol, alpha9);
    const double eps_z_sos = 1.0 + (4.0 * M_PI / vol) * (double)alpha9[8];
    ASSERT_NEAR(eps_r, eps_z_sos, 1e-4);
    ASSERT_NEAR(eps_sos, 1.0 + (eps_z_sos - 1.0) / 3.0, 1e-5);

    /* Molecular volume kernel */
    const double rho[4] = { 2e-3, 5e-4, 1e-2, 1e-5 };
    const double wt[4] = { 1.5, 2.0, 3.5, 4.0 };
    const int pt_atm[4] = { 0, 0, 1, 1 };
    double vol_a[2] = { 0 };
    const double vtot = gdft_diel_volume(rho, wt, pt_atm, 4, 1, 2, 1e-3, vol_a);
    ASSERT_NEAR(vtot, 5.0, 1e-6);
    ASSERT_NEAR(vol_a[0], 1.5, 1e-6);
    ASSERT_NEAR(vol_a[1], 3.5, 1e-6);
}

static void t_ddh_params(void) {
    gdft_ddh_param p;
    /* DD-SVWN at eps = 4.0: hyb_x = 0.25, w_slater = 0.75, w_vwn = sqrt(0.75) */
    ASSERT_EQ(gdft_ddh_params(GDFT_DDH_SVWN, 4.0, 0.05, 0.0, &p), 0);
    ASSERT_NEAR(p.hyb_x, 0.25, 1e-12);
    ASSERT_NEAR(p.hyb_lr, 0.0, 1e-12);
    ASSERT_NEAR(p.w_slater, 0.75, 1e-6);
    ASSERT_NEAR(p.w_vwn, sqrt(0.75), 1e-6);

    /* DD-BLYP at eps = 2.0: hyb_x = 0.5, w_b88 = 0.5, w_lyp = sqrt(0.5) */
    ASSERT_EQ(gdft_ddh_params(GDFT_DDH_BLYP, 2.0, 0.05, 0.0, &p), 0);
    ASSERT_NEAR(p.hyb_x, 0.5, 1e-12);
    ASSERT_NEAR(p.w_b88, 0.5, 1e-6);
    ASSERT_NEAR(p.w_lyp, sqrt(0.5), 1e-6);

    /* DDFT-VWN at eps = 2.17167 (benzene reference from examples_lotus2gaussian) */
    const double eps_bz = 1.0 / 0.460473;
    ASSERT_EQ(gdft_ddh_params(GDFT_DDH_DDFT_VWN, eps_bz, 0.05, 0.0, &p), 0);
    ASSERT_NEAR(p.hyb_x + p.hyb_lr, 0.460473, 1e-5); /* full HF exchange a0 = 1/eps */
    ASSERT_NEAR(-p.hyb_lr, 0.442497, 1e-5); /* screened HF exchange */
    ASSERT_NEAR(p.w_slater, 0.0970299, 1e-5);
    ASSERT_NEAR(p.w_vwn, 0.734525, 1e-5);
    ASSERT_NEAR(p.omega, 0.9076157, 1e-5);

    /* DS-EX-VWN: full HF + erfc screened -> hyb_x = 1.0, hyb_lr = -(1 - 1/eps), omega > 0 */
    ASSERT_EQ(gdft_ddh_params(GDFT_DDH_DS_EX_VWN, 3.0, 0.04, 2.5, &p), 0);
    ASSERT_NEAR(p.hyb_x, 1.0, 1e-12);
    ASSERT_NEAR(p.hyb_lr, -2.0 / 3.0, 1e-12);
    ASSERT_TRUE(p.omega > 0.0);
    ASSERT_NEAR(gdft_ddh_f_screened_slater(0.0), 1.0, 1e-12);
    ASSERT_NEAR(gdft_ddh_g_screened_slater(0.0), 1.0, 1e-12);
}

static void t_boys_localization(const gdft_blas *bl) {
    /* 2 orthonormal orbitals delocalized over centers at x = -2 and x = +2 */
    const double inv_s2 = 1.0 / sqrt(2.0);
    const double cmo[4] = { inv_s2, inv_s2, inv_s2, -inv_s2 };
    double dip[3 * 4] = { 0 };
    dip[0 * 4 + 0] = -2.0;
    dip[0 * 4 + 3] = 2.0;
    double lmo[4] = { 0 }, u[4] = { 0 }, spread = 0.0;
    int iters = 0;
    ASSERT_EQ(gdft_boys_localize(bl, 2, 2, cmo, dip, 50, 1e-6, lmo, u, &spread, &iters), 0);
    /* Initial spread = 0; localized spread = (-2)^2 + (+2)^2 = 8.0 */
    ASSERT_NEAR(spread, 8.0, 1e-5);
    /* Unitarity U^T U = I */
    const double u00 = u[0] * u[0] + u[2] * u[2];
    const double u11 = u[1] * u[1] + u[3] * u[3];
    const double u01 = u[0] * u[1] + u[2] * u[3];
    ASSERT_NEAR(u00, 1.0, 1e-5);
    ASSERT_NEAR(u11, 1.0, 1e-5);
    ASSERT_NEAR(u01, 0.0, 1e-5);
    /* Density invariance L L^T == C C^T == I */
    const double d00 = lmo[0] * lmo[0] + lmo[1] * lmo[1];
    const double d11 = lmo[2] * lmo[2] + lmo[3] * lmo[3];
    const double d01 = lmo[0] * lmo[2] + lmo[1] * lmo[3];
    ASSERT_NEAR(d00, 1.0, 1e-5);
    ASSERT_NEAR(d11, 1.0, 1e-5);
    ASSERT_NEAR(d01, 0.0, 1e-5);

    /* Mulliken bond assignment: each LMO localized on 1 distinct atom */
    const double ovlp[4] = { 1.0, 0.0, 0.0, 1.0 };
    const int64_t ao_atm[2] = { 0, 1 };
    double pop[4] = { 0 };
    int nc[2] = { 0 }, cent[4] = { 0 };
    ASSERT_EQ(gdft_boys_mulliken_pop(bl, 2, 2, 2, ao_atm, lmo, ovlp, pop), 0);
    ASSERT_EQ(gdft_boys_assign_bonds(pop, 2, 2, 0.2, 2, nc, cent), 0);
    ASSERT_EQ(nc[0], 1);
    ASSERT_EQ(nc[1], 1);
    ASSERT_TRUE(cent[0] != cent[2]);
}

static void t_coupling_dipro(const gdft_blas *bl) {
    /* Exact 2-state symmetric dimer: F = [[e0, h], [h, e0]], S = [[1, s], [s, 1]]
     * Eigenvalues of F C = e S C are e_+ = (e0 + h)/(1 + s), e_- = (e0 - h)/(1 - s).
     * Splitting: e_- - e_+ = 2 * (e0 * s - h) / (1 - s^2) = -2 * J_eff! */
    const double e0 = -0.5, h = -0.12, s = 0.15;
    const double ca[1] = { 1.0 }, cb[1] = { 1.0 };
    const double f_ab[4] = { e0, h, h, e0 };
    const double s_ab[4] = { 1.0, s, s, 1.0 };
    double h_mo[4] = { 0 }, s_mo[4] = { 0 }, jeff[1] = { 0 }, heff[4] = { 0 };
    ASSERT_EQ(gdft_coupling_dipro(bl, 1, 1, ca, NULL, NULL, NULL, 1, 1, cb, NULL, NULL, NULL, 2, f_ab, s_ab, h_mo, s_mo,
                  jeff, heff),
        0);
    const double e_plus = (e0 + h) / (1.0 + s);
    const double e_minus = (e0 - h) / (1.0 - s);
    ASSERT_NEAR(2.0 * fabs(jeff[0]), fabs(e_minus - e_plus), 1e-5);
    /* For 2x2 symmetric dimer, full Lowdin S^(-1/2) H S^(-1/2) off-diagonal == J_eff! */
    ASSERT_NEAR(heff[1], jeff[0], 1e-5);

    /* Pruning test: 2 fragments with 2 orbitals each, one pair has |S| = 0.3 > 0.15 */
    const int64_t fnmo[2] = { 2, 2 };
    double h4[16] = { 0 }, s4[16] = { 0 }, h_out[16] = { 0 }, s_out[16] = { 0 };
    for (int i = 0; i < 4; i++) {
        h4[i * 4 + i] = -0.5 + 0.1 * (double)i;
        s4[i * 4 + i] = 1.0;
    }
    s4[0 * 4 + 2] = s4[2 * 4 + 0] = 0.30; /* exceeds 0.15 -> prunes orbs 0 and 2 */
    s4[1 * 4 + 3] = s4[3 * 4 + 1] = 0.05; /* kept */
    int8_t keep[4] = { 0 };
    const int64_t nk = gdft_coupling_prune(2, fnmo, h4, s4, 0.15, keep, h_out, s_out);
    ASSERT_EQ(nk, 2);
    ASSERT_EQ(keep[0], 0);
    ASSERT_EQ(keep[1], 1);
    ASSERT_EQ(keep[2], 0);
    ASSERT_EQ(keep[3], 1);
    ASSERT_NEAR(s_out[0 * 2 + 1], 0.05, 1e-6);
}

static void t_gmo_kernels(const gdft_blas *bl) {
    /* Non-orthogonal 2-orbital basis with overlap S */
    const double s[4] = { 1.0, 0.3, 0.3, 1.0 };
    const double gmo[4] = { 1.0, 0.2, 0.1, 1.0 };
    double orth[4] = { 0 }, sgmo[4] = { 0 };
    ASSERT_EQ(gdft_gmo_orthonorm(bl, 2, 2, gmo, s, 1, orth), 0);
    ASSERT_EQ(gdft_gmo_overlap(bl, 2, 2, orth, s, sgmo), 0);
    ASSERT_NEAR(sgmo[0], 1.0, 1e-5);
    ASSERT_NEAR(sgmo[3], 1.0, 1e-5);
    ASSERT_NEAR(sgmo[1], 0.0, 1e-5);
    ASSERT_NEAR(sgmo[2], 0.0, 1e-5);

    /* Huzinaga-Cantu projection matrix: for closed-shell D = 2 c c^T, F c = e S c,
     * P = -(alpha/4)*(F D S + S D F) = -alpha * e * (S c)(S c)^T, so c^T P c = -alpha * e */
    const double e_j = -0.8;
    const double c[2] = { 1.0, 0.0 }; /* normalized since s[0] = 1 */
    const double d_j[4] = { 2.0, 0.0, 0.0, 0.0 };
    const double f_j[4] = { e_j * s[0], e_j * s[1], e_j * s[2], e_j * s[3] };
    const int64_t map_idx[2] = { 0, 1 };
    double p_g[4] = { 0 };
    ASSERT_EQ(gdft_gmo_proj_add(bl, 2, 2, map_idx, s, d_j, f_j, 2.0, p_g), 0);
    ASSERT_NEAR(p_g[0], -2.0 * e_j, 1e-5);
    ASSERT_NEAR(p_g[1], p_g[2], 1e-6); /* symmetric */
    (void)c;

    /* Find group LMOs & nuclear repulsion */
    const double pop[3 * 3] = {
        0.95, 0.05, 0.00, /* inside group {0, 1} */
        0.02, 0.50, 0.48, /* boundary bond 1-2 */
        0.00, 0.01, 0.99  /* outside group */
    };
    const int8_t grp[3] = { 1, 1, 0 }, bd[3] = { 0, 1, 0 }, ba[3] = { 0, 0, 1 };
    int8_t is_g[3] = { 0 };
    ASSERT_EQ(gdft_gmo_find_group_lmos(pop, 3, 3, grp, bd, ba, 0.9, 0.4, 0.1, is_g), 2);
    ASSERT_EQ(is_g[0], 1);
    ASSERT_EQ(is_g[1], 1);
    ASSERT_EQ(is_g[2], 0);

    const double z[2] = { 1.0, 1.0 }, xyz[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 2.0 };
    ASSERT_NEAR(gdft_gmo_nn_intra(2, z, xyz), 0.5, 1e-6);
    ASSERT_NEAR(gdft_gmo_nn_inter(1, z, xyz, 1, z + 1, xyz + 3), 0.5, 1e-6);
}

int main(void) {
    gdft_blas bl = test_blas();
    t_diel_iexp_and_rpa(&bl);
    t_ddh_params();
    t_boys_localization(&bl);
    t_coupling_dipro(&bl);
    t_gmo_kernels(&bl);
    return 0;
}
