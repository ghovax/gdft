#define _GNU_SOURCE
#include <dlfcn.h>
#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include "cint.h"
#include "cint_funcs.h"
#include "exact.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Symbols present in libcint.dylib not in cint_funcs.h */
extern CINTIntegralFunction int1e_grids_sph;
extern CINTIntegralFunction int3c2e_sph;
extern CINTIntegralFunction int2c2e_sph;

/* fitted two-electron energy at fixed density, solved in double */
static double fit_energy(int *atm, int *bas, double *env, const int64_t *offs, const double *dens, double hyb,
                         const int64_t *sh0, const int64_t *sh1, const float *ones) {
    enum { N = 6, NX = 3 };
    const int64_t aux_sh[2] = {4, 7};
    double v[NX * NX] = {0}, b[NX][N * N], x[NX][N * N], e = 0.0;
    float raw[NX * 21] = {0};
    const int64_t w2 = gdft_query_work((int64_t)int2c2e_sph, 2, atm, 3, bas, 7, env);
    const int64_t w3 = gdft_query_work((int64_t)int3c2e_sph, 3, atm, 3, bas, 7, env);
    gdft_int_mat((int64_t)int2c2e_sph, 0, w2, v, offs, aux_sh, aux_sh, 1, 1, NX, NX, atm, 3, bas, 7, env, 1);
    gdft_3c_pack((int64_t)int3c2e_sph, 0, w3, raw, offs, sh0, sh1, 10, aux_sh, 21, ones, ones, 0.0, atm, 3, bas, 7, env, 1);
    for (int p = 0; p < NX; p++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++) {
                const int hi = i > j ? i : j, lo = i > j ? j : i;
                x[p][i * N + j] = b[p][i * N + j] = raw[p * 21 + hi * (hi + 1) / 2 + lo];
            }
    for (int k = 0; k < NX; k++)
        for (int r = 0; r < NX; r++) {
            if (r == k) continue;
            const double f = v[r * NX + k] / v[k * NX + k];
            for (int c = 0; c < NX; c++) v[r * NX + c] -= f * v[k * NX + c];
            for (int t = 0; t < N * N; t++) x[r][t] -= f * x[k][t];
        }
    for (int k = 0; k < NX; k++)
        for (int t = 0; t < N * N; t++) x[k][t] /= v[k * NX + k];
    for (int p = 0; p < NX; p++) {
        double gp = 0.0, xp = 0.0;
        for (int t = 0; t < N * N; t++) gp += b[p][t] * dens[t], xp += x[p][t] * dens[t];
        e += 0.5 * gp * xp;
        for (int m = 0; m < N; m++)
            for (int l = 0; l < N; l++)
                for (int nu = 0; nu < N; nu++)
                    for (int s = 0; s < N; s++) e -= 0.25 * hyb * dens[m * N + l] * dens[nu * N + s] * b[p][m * N + nu] * x[p][l * N + s];
    }
    return e;
}

static void chk_fit_grad(const gdft_blas *bl, int *atm, int *bas, double *env) {
    enum { N = 6, NX = 3, NO = 2 };
    const int64_t offs[8] = {0, 1, 4, 5, 6, 7, 8, 9}, ao_sh[2] = {0, 4}, aux_sh[2] = {4, 7};
    int64_t sh0[10], sh1[10];
    gdft_sh_pairs(0, 4, sh0, sh1);
    float ones[16], occ[N * NO], dens_f[N * N], raw[NX * 21] = {0}, rm12[NX * NX] = {0}, facs[NX * N * N];
    double dens[N * N], metric[NX * NX], v[NX * NX] = {0}, deriv[3 * NX * NX] = {0}, mrows[NX * 3], grad[9] = {0};
    for (int i = 0; i < 16; i++) ones[i] = 1.0f;
    for (int i = 0; i < N * NO; i++) occ[i] = (float)(0.3 * sin(1.0 + 1.7 * i));
    for (int i = 0; i < N; i++)
        for (int j = 0; j < N; j++) {
            dens[i * N + j] = (double)occ[i * NO] * occ[j * NO] + (double)occ[i * NO + 1] * occ[j * NO + 1];
            dens_f[i * N + j] = (float)dens[i * N + j];
        }
    const double hyb = 0.4;
    const int64_t w2 = gdft_query_work((int64_t)int2c2e_sph, 2, atm, 3, bas, 7, env);
    const int64_t w3 = gdft_query_work((int64_t)int3c2e_sph, 3, atm, 3, bas, 7, env);
    gdft_int_mat((int64_t)int2c2e_sph, 0, w2, v, offs, aux_sh, aux_sh, 1, 1, NX, NX, atm, 3, bas, 7, env, 1);
    gdft_3c_pack((int64_t)int3c2e_sph, 0, w3, raw, offs, sh0, sh1, 10, aux_sh, 21, ones, ones, 0.0, atm, 3, bas, 7, env, 1);
    const int64_t kept = gdft_metric_ifac(bl, v, NX, 1e-12, rm12, 1);
    ASSERT_TRUE(kept == NX);
    gdft_df_facs(bl, raw, rm12, NX, kept, N, facs, 1);
    float coeff[NX], wts[NX * N * N], orb[4 * 3] = {0}, aux[NX * 3] = {0};
    const float *const sets[1] = {occ};
    const int64_t nset_occ[1] = {NO};
    ASSERT_TRUE(!gdft_df_gwts(bl, facs, &(const gdft_metfac){.naux = NX, .nfit = kept, .rm12 = rm12}, N, dens_f, sets,
                              nset_occ, 1, (float)hyb, coeff, wts, metric, 1));
    const int64_t w3d = gdft_query_work((int64_t)int3c2e_ip1_sph, 3, atm, 3, bas, 7, env);
    gdft_3c_grad((int64_t)int3c2e_ip1_sph, 0, w3d, offs, ao_sh, aux_sh, wts, NULL, NULL, N, ones, 0.0, orb, aux, atm, 3, bas, 7, env, 1);
    const int64_t w2d = gdft_query_work((int64_t)int2c2e_ip1_sph, 2, atm, 3, bas, 7, env);
    gdft_int_mat((int64_t)int2c2e_ip1_sph, 0, w2d, deriv, offs, aux_sh, aux_sh, 0, 3, NX, NX, atm, 3, bas, 7, env, 1);
    gdft_metric_grad(deriv, metric, NX, mrows, 1);
    const int sh_at[4] = {0, 0, 1, 2};
    for (int k = 0; k < 3; k++) {
        for (int s = 0; s < 4; s++) grad[3 * sh_at[s] + k] -= 2.0 * orb[3 * s + k];
        for (int p = 0; p < NX; p++) grad[3 * p + k] += mrows[3 * p + k] - aux[3 * p + k];
    }
    for (int a = 0; a < 3; a++)
        for (int k = 0; k < 3; k++) {
            double *x = env + atm[a * ATM_SLOTS + PTR_COORD] + k;
            const double at = *x, h = 1e-4;
            *x = at + h;
            const double up = fit_energy(atm, bas, env, offs, dens, hyb, sh0, sh1, ones);
            *x = at - h;
            const double dn = fit_energy(atm, bas, env, offs, dens, hyb, sh0, sh1, ones);
            *x = at;
            ASSERT_NEAR(grad[3 * a + k], (up - dn) / (2.0 * h), 2e-5);
        }
}

int main(void) {
    gdft_blas bl = test_blas();

    /* H2O minimal GTO basis (4 orb shells -> 6 AOs) + 3 aux s-shells (3 aux AOs) */
    const int natm = 3, nbas_orb = 4, nbas_all = 7;
    int atm[3 * ATM_SLOTS];
    memset(atm, 0, sizeof(atm));
    double env[256];
    memset(env, 0, sizeof(env));
    int off = PTR_ENV_START;

    /* Atom 0: O at (0, 0, 0), Z=8 */
    atm[0 * ATM_SLOTS + CHARGE_OF] = 8;
    atm[0 * ATM_SLOTS + PTR_COORD] = off;
    env[off++] = 0.0; env[off++] = 0.0; env[off++] = 0.0;

    /* Atom 1: H1 at (0, 1.43, 1.11), Z=1 */
    atm[1 * ATM_SLOTS + CHARGE_OF] = 1;
    atm[1 * ATM_SLOTS + PTR_COORD] = off;
    env[off++] = 0.0; env[off++] = 1.43; env[off++] = 1.11;

    /* Atom 2: H2 at (0, -1.43, 1.11), Z=1 */
    atm[2 * ATM_SLOTS + CHARGE_OF] = 1;
    atm[2 * ATM_SLOTS + PTR_COORD] = off;
    env[off++] = 0.0; env[off++] = -1.43; env[off++] = 1.11;

    int bas[7 * BAS_SLOTS];
    memset(bas, 0, sizeof(bas));

    /* Shell 0: O s (2 prims, 1 ctr) */
    bas[0 * BAS_SLOTS + ATOM_OF] = 0;
    bas[0 * BAS_SLOTS + ANG_OF] = 0;
    bas[0 * BAS_SLOTS + NPRIM_OF] = 2;
    bas[0 * BAS_SLOTS + NCTR_OF] = 1;
    bas[0 * BAS_SLOTS + PTR_EXP] = off;
    env[off++] = 5.0; env[off++] = 1.0;
    bas[0 * BAS_SLOTS + PTR_COEFF] = off;
    env[off++] = 0.4 * CINTgto_norm(0, 5.0);
    env[off++] = 0.7 * CINTgto_norm(0, 1.0);

    /* Shell 1: O p (1 prim, 1 ctr) */
    bas[1 * BAS_SLOTS + ATOM_OF] = 0;
    bas[1 * BAS_SLOTS + ANG_OF] = 1;
    bas[1 * BAS_SLOTS + NPRIM_OF] = 1;
    bas[1 * BAS_SLOTS + NCTR_OF] = 1;
    bas[1 * BAS_SLOTS + PTR_EXP] = off;
    env[off++] = 0.8;
    bas[1 * BAS_SLOTS + PTR_COEFF] = off;
    env[off++] = CINTgto_norm(1, 0.8);

    /* Shell 2: H1 s (1 prim, 1 ctr) */
    bas[2 * BAS_SLOTS + ATOM_OF] = 1;
    bas[2 * BAS_SLOTS + ANG_OF] = 0;
    bas[2 * BAS_SLOTS + NPRIM_OF] = 1;
    bas[2 * BAS_SLOTS + NCTR_OF] = 1;
    bas[2 * BAS_SLOTS + PTR_EXP] = off;
    env[off++] = 1.2;
    bas[2 * BAS_SLOTS + PTR_COEFF] = off;
    env[off++] = CINTgto_norm(0, 1.2);

    /* Shell 3: H2 s (1 prim, 1 ctr) */
    bas[3 * BAS_SLOTS + ATOM_OF] = 2;
    bas[3 * BAS_SLOTS + ANG_OF] = 0;
    bas[3 * BAS_SLOTS + NPRIM_OF] = 1;
    bas[3 * BAS_SLOTS + NCTR_OF] = 1;
    bas[3 * BAS_SLOTS + PTR_EXP] = off;
    env[off++] = 1.2;
    bas[3 * BAS_SLOTS + PTR_COEFF] = off;
    env[off++] = CINTgto_norm(0, 1.2);

    /* Aux shells 4, 5, 6: s on O, H1, H2 */
    for (int a = 0; a < 3; a++) {
        int s = 4 + a;
        bas[s * BAS_SLOTS + ATOM_OF] = a;
        bas[s * BAS_SLOTS + ANG_OF] = 0;
        bas[s * BAS_SLOTS + NPRIM_OF] = 1;
        bas[s * BAS_SLOTS + NCTR_OF] = 1;
        bas[s * BAS_SLOTS + PTR_EXP] = off;
        double e = (a == 0) ? 2.0 : 1.5;
        env[off++] = e;
        bas[s * BAS_SLOTS + PTR_COEFF] = off;
        env[off++] = CINTgto_norm(0, e);
    }

    const int64_t offs[8] = {0, 1, 4, 5, 6, 7, 8, 9};
    const int64_t n = 6, naux = 3;
    const int64_t ao_sh[6] = {0, 1, 1, 1, 2, 3};
    const int64_t sh_atm[4] = {0, 0, 1, 2};

    /* query_work & int_mat */
    int64_t w1 = gdft_query_work((int64_t)int1e_ovlp_sph, 2, atm, natm, bas, nbas_orb, env);
    int64_t w2 = gdft_query_work((int64_t)int2e_sph, 4, atm, natm, bas, nbas_orb, env);
    int64_t w3 = gdft_query_work((int64_t)int3c2e_sph, 3, atm, natm, bas, nbas_all, env);
    ASSERT_TRUE(w1 > 0 && w2 > 0 && w3 > 0);

    const int64_t bra_sh[2] = {0, nbas_orb}, aux_sh[2] = {nbas_orb, nbas_all};
    double S[36] = {0}, T[36] = {0}, V[36] = {0}, ipS[3 * 36] = {0}, metric[9] = {0};
    int64_t wkin = gdft_query_work((int64_t)int1e_kin_sph, 2, atm, natm, bas, nbas_orb, env);
    int64_t wnuc1 = gdft_query_work((int64_t)int1e_nuc_sph, 2, atm, natm, bas, nbas_orb, env);
    int64_t w2c0 = gdft_query_work((int64_t)int2c2e_sph, 2, atm, natm, bas, nbas_all, env);
    gdft_int_mat((int64_t)int1e_ovlp_sph, 0, w1, S, offs, bra_sh, bra_sh, 1, 1, n, n, atm, natm, bas, nbas_orb, env, 1);
    gdft_int_mat((int64_t)int1e_kin_sph, 0, wkin, T, offs, bra_sh, bra_sh, 1, 1, n, n, atm, natm, bas, nbas_orb, env, 1);
    gdft_int_mat((int64_t)int1e_nuc_sph, 0, wnuc1, V, offs, bra_sh, bra_sh, 1, 1, n, n, atm, natm, bas, nbas_orb, env, 1);
    int64_t wip = gdft_query_work((int64_t)int1e_ipovlp_sph, 2, atm, natm, bas, nbas_orb, env);
    gdft_int_mat((int64_t)int1e_ipovlp_sph, 0, wip, ipS, offs, bra_sh, bra_sh, 0, 3, n, n, atm, natm, bas, nbas_orb, env, 1);
    gdft_int_mat((int64_t)int2c2e_sph, 0, w2c0, metric, offs, aux_sh, aux_sh, 1, 1, naux, naux, atm, natm, bas, nbas_all, env, 1);
    for (int i = 0; i < n; i++) {
        if (i > 0) ASSERT_NEAR(S[i * n + i], 1.0, 1e-10);
        for (int j = 0; j < n; j++) ASSERT_NEAR(S[i * n + j], S[j * n + i], 1e-12);
    }
    ASSERT_TRUE(T[0] > 0.0 && V[0] < 0.0 && metric[0] > 0.0);

    /* nuc_grad, metric_grad, metric_grad_coeff */
    float dens_f[36] = {0};
    for (int i = 0; i < n; i++) dens_f[i * n + i] = 0.5f;
    dens_f[0 * n + 4] = dens_f[4 * n + 0] = 0.2f;
    dens_f[0 * n + 5] = dens_f[5 * n + 0] = 0.2f;
    float ngrad[3 * 3] = {0};
    int64_t wnuc = gdft_query_work((int64_t)int1e_ipnuc_sph, 2, atm, natm, bas, nbas_orb, env);
    gdft_nuc_grad((int64_t)int1e_ipnuc_sph, 0, wnuc, ngrad, offs, dens_f, ao_sh, n, (int64_t)(sizeof(env) / sizeof(env[0])), atm, natm, bas, nbas_orb, env, 1);
    /* Symmetry in x: H1 and H2 are at x=0, O is at x=0 -> grad_x == 0 */
    ASSERT_NEAR(ngrad[0], 0.0f, 1e-5);

    double ip2c[3 * 9] = {0};
    int64_t w2c = gdft_query_work((int64_t)int2c2e_ip1_sph, 2, atm, natm, bas, nbas_all, env);
    gdft_int_mat((int64_t)int2c2e_ip1_sph, 0, w2c, ip2c, offs, aux_sh, aux_sh, 0, 3, naux, naux, atm, natm, bas, nbas_all, env, 1);
    const double cw[3] = {1.0, 0.5, 0.5}, wts2c[9] = {1,0.1,0.1, 0.1,1,0.1, 0.1,0.1,1};
    double mgc[3 * 3] = {0}, mgw[3 * 3] = {0};
    gdft_metric_gcoeff(ip2c, cw, naux, mgc, 1);
    gdft_metric_grad(ip2c, wts2c, naux, mgw, 1);
    ASSERT_TRUE(isfinite(mgc[0]) && isfinite(mgw[0]));

    /* shell_pairs, blk_starts, schwarz, eri, shell_maxima, direct_jk, sym_halves, sum_mats, trans_dens, trans_comb */
    const int64_t npairs = nbas_orb * (nbas_orb + 1) / 2;
    int64_t sh0[10], sh1[10], starts[11];
    gdft_sh_pairs(0, nbas_orb, sh0, sh1);
    int64_t tot_blk = gdft_blk_starts(offs, sh0, sh1, sh1, npairs, starts);
    ASSERT_TRUE(tot_blk > 0);

    double schwarz[16] = {0};
    gdft_schwarz((int64_t)int2e_sph, 0, w2, schwarz, offs, sh0, sh1, npairs, nbas_orb, atm, natm, bas, nbas_orb, env, 1);
    ASSERT_TRUE(schwarz[0] > 0.0);

    double eri[6 * 6 * 6 * 6] = {0};
    gdft_eri((int64_t)int2e_sph, 0, w2, eri, offs, sh0, sh1, npairs, schwarz, nbas_orb, 1e-12, n, atm, natm, bas, nbas_orb, env, 1);

    double dens_d[36] = {0};
    for (int i = 0; i < 36; i++) dens_d[i] = (double)dens_f[i];
    double sh_max[16] = {0};
    gdft_sh_max(dens_d, offs, 1, nbas_orb, n, sh_max, 1);
    ASSERT_NEAR(sh_max[0], 0.5, 1e-12);

    double j_ref[36] = {0}, k_ref[36] = {0};
    gdft_conv_coul(&bl, eri, dens_d, 1, n, j_ref, 1);
    gdft_conv_k(eri, dens_d, 1, n, k_ref, 1);

    double half_sym[2 * 36] = {0}, jk_sym[2 * 36] = {0};
    gdft_direct_jk((int64_t)int2e_sph, 0, w2, dens_d, 1, dens_d, dens_d, 1, 0, n, offs, schwarz, nbas_orb, 1e-12, atm, natm, bas, nbas_orb, env, half_sym, 1);
    gdft_sym_halves(half_sym, 2, n, jk_sym, 1);
    for (int i = 0; i < 36; i++) {
        ASSERT_NEAR(jk_sym[i], j_ref[i], 1e-10);
        ASSERT_NEAR(jk_sym[36 + i], k_ref[i], 1e-10);
    }

    /* general=1 path + sum_mats + trans_dens + trans_comb */
    double left_tr[36] = {0}, right_tr[36] = {0}, trans_d[36] = {0}, trans_dt[36] = {0};
    for (int i = 0; i < 6; i++) { left_tr[i * 2 + 0] = 0.2 * (i + 1); right_tr[i * 2 + 1] = 0.3 * (i + 1); }
    gdft_trans_dens(left_tr, right_tr, 1, n, 2, trans_d, trans_dt, 1);
    double half_gen[3 * 36] = {0}, jk_gen[3 * 36] = {0}, tot_m[36] = {0};
    gdft_direct_jk((int64_t)int2e_sph, 0, w2, dens_d, 1, trans_d, trans_dt, 1, 1, n, offs, schwarz, nbas_orb, 1e-12, atm, natm, bas, nbas_orb, env, half_gen, 1);
    gdft_sym_halves(half_gen, 1, n, jk_gen, 1);
    gdft_trans_comb(half_gen + 36, 1, n, jk_gen + 36, 1);
    gdft_sum_mats(jk_sym, 2, n, tot_m);
    ASSERT_NEAR(tot_m[0], jk_sym[0] + jk_sym[36], 1e-12);

    /* eri_fock_deriv, rep_grad, rep_hess */
    int64_t wip2 = gdft_query_work((int64_t)int2e_ip1_sph, 4, atm, natm, bas, nbas_orb, env);
    double fc_deriv[3 * 3 * 36] = {0}, fx_deriv[3 * 3 * 36] = {0};
    gdft_eri_dfock((int64_t)int2e_ip1_sph, 0, wip2, fc_deriv, fx_deriv, offs, dens_d, dens_d, 1, schwarz, nbas_orb, 1e-12, n, natm, atm, natm, bas, nbas_orb, env, 1);
    double rgrad[4 * 3] = {0};
    gdft_rep_grad((int64_t)int2e_ip1_sph, 0, wip2, rgrad, offs, dens_d, dens_d, cw, 1, dens_d, dens_d, cw, 1, schwarz, nbas_orb, 1e-12, n, atm, natm, bas, nbas_orb, env, 1);
    int64_t wh2a = gdft_query_work((int64_t)int2e_ipip1_sph, 4, atm, natm, bas, nbas_orb, env);
    int64_t wh2b = gdft_query_work((int64_t)int2e_ipvip1_sph, 4, atm, natm, bas, nbas_orb, env);
    double rhess[3 * 3 * 9] = {0};
    gdft_rep_hess((int64_t)int2e_ipip1_sph, 0, wh2a, rhess, offs, sh_atm, 0, 1, dens_d, dens_d, cw, 1, dens_d, dens_d, cw, 1, schwarz, nbas_orb, 1e-12, n, natm, 1.0, atm, natm, bas, nbas_orb, env, 1);
    gdft_rep_hess((int64_t)int2e_ipvip1_sph, 0, wh2b, rhess, offs, sh_atm, 1, 1, dens_d, dens_d, cw, 1, dens_d, dens_d, cw, 1, schwarz, nbas_orb, 1e-12, n, natm, 1.0, atm, natm, bas, nbas_orb, env, 1);
    ASSERT_TRUE(isfinite(rgrad[0]) && isfinite(rhess[0]));

    /* grids & chg family (int1e_grids_sph, int1e_grids_ip_sph, int1e_grids_ipip_sph, int1e_grids_ipvip_sph) */
    const double pts[9] = {0.5, 0.2, 0.3,  -0.4, 0.5, -0.2,  0.1, -0.3, 0.6};
    const int64_t pt_own[3] = {0, 1, 2};
    const double chgs[3] = {0.1, -0.2, 0.1};
    const double chg_exp[1] = {1.0};
    const int64_t blks_g[3] = {0, 3, 0};
    const int64_t len_env = off;
    double grp[256];
    memset(grp, 0, sizeof(grp));
    gdft_chg_params(env, len_env, pts, 3, chg_exp, 1, NGRIDS, PTR_GRIDS, PTR_RINV_ZETA, grp);

    double elec_q[3 * 3 * 3] = {0}, ops_q[3 * 3 * 36] = {0};
    gdft_q_deriv1((int64_t)int1e_grids_ip_sph, 0, elec_q, ops_q, offs, sh_atm, pt_own, sh0, sh1, npairs, blks_g, 1, grp, len_env + 9, dens_d, chgs, n, 3, natm, atm, natm, bas, nbas_orb, env, 1);
    double chess[3 * 3 * 9] = {0};
    void *fn_ipip = dlsym(RTLD_DEFAULT, "int1e_grids_ipip_sph");
    if (fn_ipip)
        gdft_chg_hess((int64_t)fn_ipip, (int64_t)int1e_grids_ipvip_sph, chess, offs, sh_atm, pt_own, sh0, sh1, npairs, blks_g, 1, grp, len_env + 9, dens_d, chgs, n, natm, atm, natm, bas, nbas_orb, env, 1);

    const int64_t row_off[11] = {0, 1, 4, 5, 6, 9, 10, 11, 14, 15, 21};
    float chg_v[21 * 3] = {0};
    gdft_chg_vpot((int64_t)int1e_grids_sph, 0, chg_v, 0, 3, row_off, offs, sh0, sh1, npairs, blks_g, 1, grp, len_env + 9, atm, natm, bas, nbas_orb, env, 1);
    double fn_rows[6 * 3] = {0}, pt_rows[3 * 3] = {0};
    gdft_chg_grad((int64_t)int1e_grids_ip_sph, 0, fn_rows, pt_rows, offs, sh0, sh1, npairs, blks_g, 1, grp, len_env + 9, dens_d, chgs, n, 3, atm, natm, bas, nbas_orb, env, 1);

    /* grid_vpot, grid_ctr, grid_grad */
    env[NGRIDS] = 3;
    env[PTR_GRIDS] = off;
    for (int i = 0; i < 9; i++) env[off + i] = pts[i];
    double gv[3 * 36] = {0}, gc[2 * 6 * 3] = {0}, gg[6 * 3] = {0};
    const int8_t gmask[3] = {1, 1, 1};
    gdft_grid_vpot((int64_t)int1e_grids_sph, 0, gv, offs, sh0, sh1, npairs, n, 3, atm, natm, bas, nbas_orb, env, 1);
    gdft_grid_ctr((int64_t)int1e_grids_sph, 0, gc, offs, sh0, sh1, npairs, left_tr, 2, n, 3, atm, natm, bas, nbas_orb, env, 1);
    gdft_grid_grad((int64_t)int1e_grids_ip_sph, 0, gg, offs, ao_sh, left_tr, right_tr, chgs, gmask, 3, atm, natm, bas, nbas_orb, env, 1);
    ASSERT_TRUE(isfinite(gv[0]) && isfinite(gc[0]) && isfinite(gg[0]));

    /* scr_pairs, row_fns, act_pairs, pack_rows, surf_vpot, surf_rows, scatter_rows */
    int64_t sp0[10], sp1[10], sroff[11];
    int64_t nsp = gdft_scr_pairs(offs, nbas_orb, 1e-12, sp0, sp1, sroff, atm, natm, bas, nbas_orb, env);
    ASSERT_TRUE(nsp > 0);
    int64_t kf[10], ks[10], aroff[11];
    int64_t nact = gdft_act_pairs(dens_f, offs, n, sp0, sp1, nsp, 1e-6, kf, ks, aroff, 1);
    ASSERT_TRUE(nact > 0);
    const int64_t rows = aroff[nact];
    int64_t ao0[36], ao1[36];
    float off_d[36], pack_r[36], surf_v[3] = {0}, ints_s[36 * 3] = {0}, wts_s[3] = {1,1,1}, scat[36] = {0};
    gdft_row_fns(offs, kf, ks, nact, ao0, ao1, off_d);
    gdft_pack_rows(dens_f, 1, n, ao0, ao1, off_d, rows, pack_r, 1);
    for (int i = 0; i < rows * 3; i++) ints_s[i] = 0.1f * (i + 1);
    gdft_surf_vpot(&bl, pack_r, 1, ints_s, rows, 3, 0, 3, surf_v);
    gdft_surf_rows(&bl, wts_s, 1, 3, 0, ints_s, rows, 3, 0, pack_r);
    gdft_scatter_rows(pack_r, 1, rows, ao0, ao1, n, scat, 1);
    ASSERT_TRUE(isfinite(surf_v[0]) && isfinite(scat[0]));

    /* 3c family: 3c_blks, 3c_blk_grad, 3c_wts, 3c_full, 3c_deriv, 3c_mirror, 3c_pack, 3c_grad */
    const int64_t bnds3[2] = {0, 1}, blk0_3[1] = {0}, aux_sh0[1] = {nbas_orb};
    double out3_blk[64] = {0}, out3_bg[3 * 3] = {0}, out3_wts[36] = {0};
    gdft_3c_blks((int64_t)int3c2e_sph, 0, w3, out3_blk, blk0_3, bnds3, 1, sh0, sh1, aux_sh0, atm, natm, bas, nbas_all, env, 1);
    int64_t w3ip1 = gdft_query_work((int64_t)int3c2e_ip1_sph, 3, atm, natm, bas, nbas_all, env);
    int64_t w3ip2 = gdft_query_work((int64_t)int3c2e_ip2_sph, 3, atm, natm, bas, nbas_all, env);
    gdft_3c_blk_grad((int64_t)int3c2e_ip1_sph, 0, w3ip1, out3_bg, bnds3, 1, sh0, sh1, aux_sh0, offs, offs[nbas_orb], cw, dens_d, n, atm, natm, bas, nbas_all, env, 1);
    gdft_3c_blk_grad((int64_t)int3c2e_ip2_sph, 0, w3ip2, out3_bg, bnds3, 1, sh0, sh1, aux_sh0, offs, offs[nbas_orb], cw, dens_d, n, atm, natm, bas, nbas_all, env, 1);
    gdft_3c_wts((int64_t)int3c2e_sph, 0, w3, out3_wts, offs, sh0, sh1, npairs, aux_sh, cw, n, atm, natm, bas, nbas_all, env, 1);

    float out3_full[6 * 6 * 3] = {0}, out3_deriv[3 * 6 * 6 * 3] = {0}, out3_pack[3 * 21] = {0};
    float schw_f[16], aux_bnd[3] = {10.0f, 10.0f, 10.0f};
    for (int i = 0; i < 16; i++) schw_f[i] = (float)schwarz[i];
    gdft_3c_full((int64_t)int3c2e_sph, 0, w3, out3_full, offs, sh0, sh1, aux_sh, npairs, 1, n, naux, atm, natm, bas, nbas_all, env, 1);
    gdft_3c_deriv((int64_t)int3c2e_ip1_sph, 0, w3ip1, out3_deriv, offs, ao_sh, aux_sh, 3, n, naux, 1, schw_f, aux_bnd, 1e-12, atm, natm, bas, nbas_all, env, 1);
    gdft_3c_mirror(out3_deriv, 3, n, naux, 0, 1);
    float out3_deriv9[9 * 6 * 6 * 3] = {0};
    gdft_3c_mirror(out3_deriv9, 9, n, naux, 1, 1);
    gdft_3c_pack((int64_t)int3c2e_sph, 0, w3, out3_pack, offs, sh0, sh1, npairs, aux_sh, 21, schw_f, aux_bnd, 1e-12, atm, natm, bas, nbas_all, env, 1);

    float wts3_f[3 * 6 * 6] = {1, 0.5f, 0.5f}, cw_f[3] = {1, 0.5f, 0.5f}, orb_r[6 * 3] = {0}, aux_r[3 * 3] = {0};
    gdft_3c_grad((int64_t)int3c2e_ip1_sph, 0, w3ip1, offs, ao_sh, aux_sh, wts3_f, cw_f, dens_f, n, schw_f, 1e-12, orb_r, aux_r, atm, natm, bas, nbas_all, env, 1);
    gdft_3c_grad((int64_t)int3c2e_ip1_sph, 0, w3ip1, offs, ao_sh, aux_sh, NULL, cw_f, dens_f, n, schw_f, 1e-12, orb_r, aux_r, atm, natm, bas, nbas_all, env, 1);
    ASSERT_TRUE(isfinite(out3_full[0]) && isfinite(out3_pack[0]) && isfinite(orb_r[0]));

    chk_fit_grad(&bl, atm, bas, env);
    return _gdft_nfail ? 1 : 0;
}
