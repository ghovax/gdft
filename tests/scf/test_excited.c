#include "gdft.h"
#include "test.h"
#include "test_blas.h"
#include <math.h>
#include <string.h>

/* two basis functions, one occupied and one virtual orbital: the moment is the weighted off-diagonal element */
static void t_exc_mom(void) {
    const gdft_blas blas = test_blas();
    const double occ[2] = { 1.0, 0.0 }, virt[2] = { 0.0, 1.0 };
    double ints[12], out[6];
    for (int k = 0; k < 3; k++) {
        ints[4 * k] = 9.0, ints[4 * k + 1] = 1.0 + k, ints[4 * k + 2] = -(2.0 + k), ints[4 * k + 3] = 9.0;
    }
    const double amps[2] = { 1.0, -0.5 };
    ASSERT_EQ(gdft_exg_tmom(&blas, 2, 1, 1, 2, 1, occ, virt, ints, 0, amps, 2.0, out), 0);
    for (int k = 0; k < 3; k++) {
        ASSERT_NEAR(out[k], 2.0 * (1.0 + k), 1e-6);
        ASSERT_NEAR(out[3 + k], -1.0 * (1.0 + k), 1e-6);
    }
    ASSERT_EQ(gdft_exg_tmom(&blas, 2, 1, 1, 2, 1, occ, virt, ints, 1, amps, 2.0, out), 0);
    for (int k = 0; k < 3; k++)
        ASSERT_NEAR(out[k], -2.0 * (2.0 + k), 1e-6);
    ASSERT_EQ(gdft_exg_tmom(&blas, 2, 0, 1, 2, 1, occ, virt, ints, 0, amps, 2.0, out), 1);
}

/* Unit orbitals and three fitting functions: the weights are homogeneous in the integrals, so their contraction with
 * the three-center tensor t and with the metric V both equal the exchange energy written with four-index integrals,
 * whose like-amplitude terms are (ij|ab) and not (ia|jb) */
static void t_exc_kwt(void) {
    enum { N = 4,
        O = 2,
        V = 2,
        NX = 3 };
    const gdft_blas bl = test_blas();
    const double root[NX * NX] = { 1.0, 0.0, 0.0, 0.3, 0.8, 0.0, -0.2, 0.1, 0.6 };
    double t[NX][N][N], facs[NX][N][N] = { { { 0 } } }, occ[N * O] = { 0 }, virt[N * V] = { 0 };
    for (int p = 0; p < NX; p++)
        for (int i = 0; i < N; i++)
            for (int j = 0; j < N; j++)
                t[p][i][j] = sin((double)(7 * p + 3 * (i < j ? i : j) + (i < j ? j : i) * (i < j ? j : i)) + 0.4);
    for (int q = 0; q < NX; q++)
        for (int p = 0; p < NX; p++)
            for (int e = 0; e < N * N; e++)
                (&facs[q][0][0])[e] += root[p * NX + q] * (&t[p][0][0])[e];
    for (int i = 0; i < O; i++)
        occ[i * O + i] = 1.0;
    for (int a = 0; a < V; a++)
        virt[(O + a) * V + a] = 1.0;
    /* V = (R R^T)^-1 by Gauss-Jordan */
    double work[NX][2 * NX] = { { 0 } };
    for (int p = 0; p < NX; p++) {
        for (int q = 0; q < NX; q++)
            for (int k = 0; k < NX; k++)
                work[p][q] += (double)root[p * NX + k] * root[q * NX + k];
        work[p][NX + p] = 1.0;
    }
    for (int c = 0; c < NX; c++)
        for (int r = 0; r < NX; r++) {
            const double scl = r == c ? 1.0 / work[c][c] : work[r][c] / work[c][c];
            for (int k = 2 * NX - 1; k >= 0; k--)
                work[r][k] = r == c ? work[r][k] * scl : work[r][k] - scl * work[c][k];
        }
    const double x[O * V] = { 0.7, -0.2, 0.4, 0.5 }, y[O * V] = { 0.1, 0.3, -0.4, 0.2 }, zero[N * N] = { 0 };
    const double frac = 0.25;
    for (int paired = 0; paired < 2; paired++) {
        double expect = 0.0;
        for (int i = 0; i < O; i++)
            for (int j = 0; j < O; j++)
                for (int a = 0; a < V; a++)
                    for (int b = 0; b < V; b++) {
                        double like = 0.0, cross = 0.0;
                        for (int q = 0; q < NX; q++) {
                            like += (double)facs[q][i][j] * facs[q][O + a][O + b];
                            cross += (double)facs[q][O + a][j] * facs[q][i][O + b];
                        }
                        expect += like * x[i * V + a] * x[j * V + b];
                        if (paired)
                            expect += like * y[i * V + a] * y[j * V + b] + 2.0 * cross * x[i * V + a] * y[j * V + b];
                    }
        expect *= -2.0 * frac;
        double three[NX * N * N] = { 0 }, metric[NX * NX] = { 0 };
        ASSERT_EQ(gdft_exg_dfk(&bl, NX, NX, N, O, V, 1, frac, &facs[0][0][0], root, occ, virt, zero, x, y, paired,
                      three, metric),
            0);
        double on_three = 0.0, on_metric = 0.0;
        for (int e = 0; e < NX * N * N; e++)
            on_three += (double)three[e] * (&t[0][0][0])[e];
        for (int p = 0; p < NX; p++)
            for (int q = 0; q < NX; q++)
                on_metric += (double)metric[p * NX + q] * work[p][NX + q];
        ASSERT_NEAR(on_three, expect, 1e-5 * (1.0 + fabs(expect)));
        ASSERT_NEAR(on_metric, expect, 1e-5 * (1.0 + fabs(expect)));
    }
}

static int symmetrized_tiles_match_loops(void) {
    const int64_t dims[] = { 1, 3, 4, 7, 64, 65, 131 };
    int bad = 0;
    for (int d = 0; d < 7; d++) {
        const int64_t n = dims[d], nn = n * n;
        double *a = malloc((size_t)nn * sizeof(double)), *out = malloc((size_t)nn * sizeof(double));
        double *inplace = malloc((size_t)nn * sizeof(double));
        for (int64_t e = 0; e < nn; e++)
            a[e] = (double)((e * 37) % 101) / 16.0, out[e] = (double)(e % 5);
        memcpy(inplace, a, (size_t)nn * sizeof(double));
        gdft_symz(n, a, 0.5, -1.0, 1, out, 2);
        gdft_symz(n, inplace, 0.25, 1.0, 0, inplace, 2);
        for (int64_t i = 0; i < n; i++)
            for (int64_t j = 0; j < n; j++) {
                const double acc = (double)((i * n + j) % 5) + 0.5 * (a[i * n + j] - a[j * n + i]);
                bad += out[i * n + j] != acc || inplace[i * n + j] != 0.25 * (a[i * n + j] + a[j * n + i]);
            }
        free(a), free(out), free(inplace);
    }
    return bad;
}

int main(void) {
    t_exc_kwt();
    t_exc_mom();
    ASSERT_EQ(symmetrized_tiles_match_loops(), 0);
    gdft_blas bl = test_blas();
    /* Davidson orthonormalization */
    const double bas0[2 * 4] = {
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0
    };
    const double dirs[2 * 4] = {
        1.0, 1.0, 1.0, 0.0, /* new component along (0,0,1,0) */
        2.0, -1.0, 0.0, 0.0 /* linearly dependent on basis0 -> dropped */
    };
    double orth_out[2 * 4] = { 0 };
    int64_t out_cnt = 0;
    ASSERT_EQ(gdft_dav_orth(&bl, 2, 2, 4, 1, 1e-5, dirs, bas0, orth_out, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 1);
    ASSERT_NEAR(orth_out[0], 0.0, 1e-6);
    ASSERT_NEAR(orth_out[1], 0.0, 1e-6);
    ASSERT_NEAR(fabs(orth_out[2]), 1.0, 1e-6);
    ASSERT_NEAR(orth_out[3], 0.0, 1e-6);

    /* TDA Ritz on 3x3 symmetric matrix with full 3-vector basis */
    const double A[9] = {
        2.0, 0.3, 0.1,
        0.3, 4.0, 0.2,
        0.1, 0.2, 6.0
    };
    const double B[9] = {
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0,
        0.0, 0.0, 1.0
    };
    double evals[2] = { 0 }, coeff[3 * 2] = { 0 }, vecs[2 * 3] = { 0 }, res[2 * 3] = { 0 };
    ASSERT_EQ(gdft_dav_tda(&bl, 3, 3, 2, 1, B, A, evals, coeff, vecs, res), 0);
    ASSERT_TRUE(evals[0] < evals[1]);
    /* Residual norms must be ~0 since B spans the full space */
    for (int i = 0; i < 6; i++)
        ASSERT_NEAR(res[i], 0.0, 1e-5);
    /* Verify A * v0 == evals[0] * v0 */
    for (int i = 0; i < 3; i++) {
        double av = 0.0;
        for (int j = 0; j < 3; j++)
            av += A[i * 3 + j] * vecs[j];
        ASSERT_NEAR(av, evals[0] * vecs[i], 1e-5);
    }

    /* Davidson correction */
    const double energies[2] = { 1.5, 3.0 };
    const int8_t pending[2] = { 1, 0 };
    const double gaps[4] = { 2.0, 3.5, 5.0, 7.0 };
    const double r0[2 * 4] = { 0.2, -0.4, 0.6, 0.0, 1.0, 1.0, 1.0, 1.0 };
    double corr[2 * 4] = { 0 };
    int64_t corr_cnt = 0;
    ASSERT_EQ(gdft_dav_corr(2, 4, 0, 1, 0.1, energies, pending, gaps, r0, NULL, corr, &corr_cnt), 0);
    ASSERT_EQ(corr_cnt, 1);
    ASSERT_NEAR(corr[0], 0.2 / (2.0 - 1.5), 1e-6);
    ASSERT_NEAR(corr[1], -0.4 / (3.5 - 1.5), 1e-6);

    /* RPA Ritz on 2x2 diagonal (A+B)=diag(4,9), (A-B)=diag(1,4) -> omega = sqrt(4*1)=2, sqrt(9*4)=6 */
    const double id2[4] = { 1.0, 0.0, 0.0, 1.0 };
    const double apb[4] = { 4.0, 0.0, 0.0, 9.0 };
    const double amb[4] = { 1.0, 0.0, 0.0, 4.0 };
    double rpa_e[2] = { 0 }, pc[4] = { 0 }, mc[4] = { 0 }, pl[4] = { 0 }, mn[4] = { 0 }, rp[4] = { 0 }, rm[4] = { 0 };
    ASSERT_EQ(gdft_dav_rpa(&bl, 2, 2, 2, 1, id2, apb, amb, rpa_e, pc, mc, pl, mn, rp, rm), 0);
    ASSERT_NEAR(rpa_e[0], 2.0, 1e-5);
    ASSERT_NEAR(rpa_e[1], 6.0, 1e-5);

    /* MO build_facs + mo_coul: naux=2, n=2, o=1, v=1 */
    const double stor[2 * 4] = {
        1.0, 0.2, 0.2, 0.5,
        0.3, 0.4, 0.4, 0.8
    };
    const double occ[2] = { 0.8, 0.6 };
    const double virt[2] = { -0.6, 0.8 };
    double b_oo[2] = { 0 }, b_ov[2] = { 0 }, b_vv[2] = { 0 };
    ASSERT_EQ(gdft_mo_facs(&bl, 2, 2, 1, 1, 1, stor, occ, virt, b_oo, b_ov, b_vv), 0);
    for (int P = 0; P < 2; P++) {
        double exp_oo = 0.0, exp_ov = 0.0;
        for (int u = 0; u < 2; u++)
            for (int w = 0; w < 2; w++) {
                exp_oo += occ[u] * stor[P * 4 + u * 2 + w] * occ[w];
                exp_ov += occ[u] * stor[P * 4 + u * 2 + w] * virt[w];
            }
        ASSERT_NEAR(b_oo[P], exp_oo, 1e-5);
        ASSERT_NEAR(b_ov[P], exp_ov, 1e-5);
    }
    const int64_t m_in[1] = { 1 };
    const double *b_in[1] = { b_ov };
    const double trial[1] = { 2.0 };
    const double *trials[1] = { trial };
    double out_a_buf[1] = { 0 };
    double *out_a[1] = { out_a_buf };
    ASSERT_EQ(gdft_mo_coul(&bl, 2, 1, 1, 2.0, 1, m_in, b_in, trials, m_in, b_in, out_a, NULL, NULL, NULL), 0);
    const double expected_coul = 2.0 * (b_ov[0] * b_ov[0] + b_ov[1] * b_ov[1]) * 2.0;
    ASSERT_NEAR(out_a_buf[0], expected_coul, 1e-5);

    /* Extra dav_orth edge cases: m=0, k=0, all dependent, zero dir */
    ASSERT_EQ(gdft_dav_orth(&bl, 0, 2, 4, 1, 1e-5, dirs, bas0, orth_out, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 0);
    const double dirs_k0[2 * 3] = { 3.0, 0.0, 0.0, 0.0, 4.0, 0.0 };
    double orth_k0[2 * 3] = { 0 };
    ASSERT_EQ(gdft_dav_orth(&bl, 2, 0, 3, 1, 1e-5, dirs_k0, NULL, orth_k0, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 2);
    const double dirs_dep[4] = { 1.0, 0.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_dav_orth(&bl, 1, 2, 4, 1, 1e-5, dirs_dep, bas0, orth_out, &out_cnt), 0);
    ASSERT_EQ(out_cnt, 0);

    /* dav_corr: all converged, floor clamping, and paired RPA */
    const int8_t none_pend[2] = { 0, 0 };
    ASSERT_EQ(gdft_dav_corr(2, 4, 0, 1, 0.1, energies, none_pend, gaps, r0, NULL, corr, &corr_cnt), 0);
    ASSERT_EQ(corr_cnt, 0);
    const double gaps_flr[4] = { 1.5, 1.52, 1.48, 3.0 };
    const int8_t pend1[1] = { 1 };
    const double e1[1] = { 1.5 };
    const double r_flr[4] = { 0.1, 0.2, -0.3, 0.4 };
    ASSERT_EQ(gdft_dav_corr(1, 4, 0, 1, 0.1, e1, pend1, gaps_flr, r_flr, NULL, corr, &corr_cnt), 0);
    ASSERT_EQ(corr_cnt, 1);
    ASSERT_NEAR(corr[1], 0.2 / 0.1, 1e-6);
    ASSERT_NEAR(corr[2], -0.3 / -0.1, 1e-6);

    const double p_en[3] = { 1.0, 1.0, 1.0 };
    const int8_t p_pend[3] = { 1, 1, 1 };
    const double p_gaps[2] = { 2.0, 1.01 };
    const double rp_in[6] = { 0.3, 0.4, 1.0, 0.0, 0.01, 0.0 };
    const double rm_in[6] = { 0.3, 0.4, 0.01, 0.0, 1.0, 0.0 };
    double p_corr[6 * 2] = { 0 };
    ASSERT_EQ(gdft_dav_corr(3, 2, 1, 1, 0.1, p_en, p_pend, p_gaps, rp_in, rm_in, p_corr, &corr_cnt), 0);
    ASSERT_EQ(corr_cnt, 4);

    /* dav_rpa_ritz error paths: non-PD A-B and non-PD A+B */
    const double neg_amb[4] = { -1.0, 0.0, 0.0, 4.0 };
    const double neg_apb[4] = { -1.0, 0.0, 0.0, 4.0 };
    ASSERT_EQ(gdft_dav_rpa(&bl, 2, 2, 2, 1, id2, apb, neg_amb, rpa_e, pc, mc, pl, mn, rp, rm), 1);
    ASSERT_EQ(gdft_dav_rpa(&bl, 2, 2, 2, 1, id2, neg_apb, amb, rpa_e, pc, mc, pl, mn, rp, rm), 2);

    /* gdft_mo_ex: cnt=0, right!=NULL (trans=0,1, chunked), full!=NULL */
    double ex_res[2 * 2 * 2] = { 0 };
    ASSERT_EQ(gdft_mo_ex(&bl, 3, 1, 2, 2, 1, 0, NULL, NULL, 0, NULL, NULL, NULL, 2, 2, 1, ex_res), 0);
    const double left_ex[3 * 1 * 2] = {
        1.0, 0.5,
        0.2, -0.3,
        0.4, 0.7
    };
    const double right_ex[3 * 2 * 1] = {
        0.6, -0.1,
        0.3, 0.8,
        -0.2, 0.5
    };
    const double trials_ex[2 * 2 * 2] = {
        1.0, 2.0, 3.0, 4.0,
        -1.0, 0.5, 0.25, 2.0
    };
    ASSERT_EQ(gdft_mo_ex(&bl, 3, 1, 2, 2, 1, 2, left_ex, trials_ex, 0, right_ex, NULL, NULL, 0, 2, 1, ex_res), 0);
    for (int c = 0; c < 2; c++) {
        double ref = 0.0;
        for (int p = 0; p < 3; p++)
            for (int x = 0; x < 2; x++)
                for (int y = 0; y < 2; y++)
                    ref += left_ex[p * 2 + x] * trials_ex[c * 4 + x * 2 + y] * right_ex[p * 2 + y];
        ASSERT_NEAR(ex_res[c], ref, 1e-5);
    }
    double ex_res_t[2] = { 0 };
    ASSERT_EQ(gdft_mo_ex(&bl, 3, 1, 2, 2, 1, 2, left_ex, trials_ex, 1, right_ex, NULL, NULL, 0, 2, 1, ex_res_t), 0);
    for (int c = 0; c < 2; c++) {
        double ref = 0.0;
        for (int p = 0; p < 3; p++)
            for (int x = 0; x < 2; x++)
                for (int y = 0; y < 2; y++)
                    ref += left_ex[p * 2 + x] * trials_ex[c * 4 + y * 2 + x] * right_ex[p * 2 + y];
        ASSERT_NEAR(ex_res_t[c], ref, 1e-5);
    }
    /* full != NULL builds virt^T full_P virt on the fly (n=2, v=2, y=2) */
    const double full_ex[2 * 4] = {
        1.0, 0.2, 0.2, 0.5,
        0.3, -0.1, -0.1, 0.8
    };
    const double virt_ex[2 * 2] = { 1.0, 0.0, 0.0, 1.0 };
    const double left_ex2[2 * 1 * 2] = { 1.0, 0.5, 0.2, -0.3 };
    double ex_res_full[2] = { 0 };
    ASSERT_EQ(gdft_mo_ex(&bl, 2, 1, 2, 2, 2, 1, left_ex2, trials_ex, 0, NULL, full_ex, virt_ex, 2, 1, 1, ex_res_full), 0);
    for (int a = 0; a < 2; a++) {
        double ref = 0.0;
        for (int p = 0; p < 2; p++)
            for (int x = 0; x < 2; x++)
                for (int y = 0; y < 2; y++)
                    ref += left_ex2[p * 2 + x] * trials_ex[x * 2 + y] * full_ex[p * 4 + y * 2 + a];
        ASSERT_NEAR(ex_res_full[a], ref, 1e-5);
    }

    /* exgrad_ch_blk_f, zvec_rhs_f, zvec_dm_f, w_f, 1e_f */
    const double eg_occ[3 * 1] = { 1.0, 0.0, 0.0 };
    const double eg_virt[3 * 2] = { 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 };
    const double eg_exc[1 * 2] = { 0.6, -0.2 };
    const double eg_deexc[1 * 2] = { 0.1, 0.05 };
    double p_oo[1] = { 0 }, p_vv[4] = { 0 }, unrel[9] = { 0 }, sym_tr[9] = { 0 }, asym_tr[9] = { 0 };
    ASSERT_EQ(gdft_exg_chblk(&bl, 3, 0, 2, 1, eg_occ, eg_virt, eg_exc, eg_deexc, p_oo, p_vv, unrel, sym_tr, asym_tr), 0);
    ASSERT_EQ(gdft_exg_chblk(&bl, 3, 1, 2, 1, eg_occ, eg_virt, eg_exc, eg_deexc, p_oo, p_vv, unrel, sym_tr, asym_tr), 0);
    ASSERT_NEAR(p_oo[0], -(0.36 + 0.04 + 0.01 + 0.0025), 1e-6);
    ASSERT_NEAR(sym_tr[0 * 3 + 1], 0.7, 1e-6);
    ASSERT_NEAR(sym_tr[1 * 3 + 0], 0.7, 1e-6);
    ASSERT_NEAR(asym_tr[0 * 3 + 1], 0.5, 1e-6);
    ASSERT_NEAR(asym_tr[1 * 3 + 0], -0.5, 1e-6);

    const double eg_fock[9] = { 1.0, 0.1, 0.0, 0.1, 2.0, 0.0, 0.0, 0.0, 3.0 };
    const double eg_eps[3] = { 1.0, 2.0, 3.0 };
    const double eg_vpot[9] = { 0.2, 0.0, 0.0, 0.0, 0.3, 0.0, 0.0, 0.0, 0.4 };
    double half_o[3] = { 0 }, half_v[6] = { 0 }, zv_rhs[2] = { 0 };
    ASSERT_EQ(gdft_exg_zrhs(&bl, 3, 0, 2, 1, eg_occ, eg_virt, p_oo, p_vv, eg_exc, eg_deexc, eg_vpot, eg_vpot, eg_vpot, eg_vpot, half_o, half_v, zv_rhs), 0);
    ASSERT_EQ(gdft_exg_zrhs(&bl, 3, 1, 2, 1, eg_occ, eg_virt, p_oo, p_vv, eg_exc, eg_deexc, eg_vpot, eg_vpot, eg_vpot, eg_vpot, half_o, half_v, zv_rhs), 0);

    const double rot[2] = { 0.1, -0.2 };
    double resp_ao[9] = { 0 }, diff_ao[9] = { 0 };
    ASSERT_EQ(gdft_exg_zdm(&bl, 3, 0, 2, 1, eg_occ, eg_virt, rot, unrel, resp_ao, diff_ao), 0);
    ASSERT_EQ(gdft_exg_zdm(&bl, 3, 1, 2, 1, eg_occ, eg_virt, rot, unrel, resp_ao, diff_ao), 0);
    ASSERT_NEAR(resp_ao[0 * 3 + 1], 0.1, 1e-6);
    ASSERT_NEAR(diff_ao[0 * 3 + 1], unrel[0 * 3 + 1] + 0.1, 1e-6);

    double ew[9] = { 0 };
    ASSERT_EQ(gdft_exg_w(&bl, 3, 0, 2, 1, eg_eps, eg_occ, eg_virt, p_oo, p_vv, rot, half_o, half_v, eg_vpot, ew), 0);
    ASSERT_EQ(gdft_exg_w(&bl, 3, 1, 2, 1, eg_eps, eg_occ, eg_virt, p_oo, p_vv, rot, half_o, half_v, eg_vpot, ew), 0);
    ASSERT_NEAR(ew[0 * 3 + 1], ew[1 * 3 + 0], 1e-6);
    /* unit orbitals, no potentials: the occupied block of W is the orbital energy times the unrelaxed block */
    const double none[9] = { 0 }, p_one[1] = { 2.0 }, p_two[4] = { 0 }, z_none[2] = { 0 };
    double ew_eps[9] = { 0 };
    ASSERT_EQ(gdft_exg_w(&bl, 3, 1, 2, 1, eg_eps, eg_occ, eg_virt, p_one, p_two, z_none, none, none, none, ew_eps), 0);
    ASSERT_NEAR(ew_eps[0], 2.0, 1e-6);

    const int64_t ao_atm3[3] = { 0, 0, 1 };
    double core_d[3 * 9] = { 0 }, ovlp_d[3 * 9] = { 0 }, grad_1e[2 * 3] = { 0 };
    core_d[0] = 1.0;
    ovlp_d[0] = 0.5;
    ASSERT_EQ(gdft_exg_1e(3, 2, 1, core_d, ovlp_d, diff_ao, ew, ao_atm3, grad_1e), 0);
    ASSERT_NEAR(grad_1e[0], -2.0 * diff_ao[0] + 1.0 * ew[0], 1e-5);

    /* exgrad_df_j_wt_f & exgrad_df_k_f */
    const double df_facs[2 * 9] = {
        1, 0, 0, 0, 1, 0, 0, 0, 1,
        0, 1, 0, 1, 0, 0, 0, 0, 0.5
    };
    const double inv_root[4] = { 1, 0, 0, 1 };
    double tc_j[2 * 9] = { 0 }, metric_j[4] = { 0 };
    ASSERT_EQ(gdft_exg_dfjw(&bl, 2, 2, 3, 1, df_facs, inv_root, eg_fock, diff_ao, sym_tr, tc_j, metric_j), 0);
    ASSERT_EQ(gdft_exg_dfjw(&bl, 2, 2, 3, 1, df_facs, inv_root, eg_fock, diff_ao, NULL, tc_j, metric_j), 0);
    ASSERT_TRUE(metric_j[0] != 0.0);

    double tc_k[2 * 9] = { 0 }, metric_k[4] = { 0 };
    ASSERT_EQ(gdft_exg_dfk(&bl, 2, 2, 3, 0, 2, 1, 0.25, df_facs, inv_root, eg_occ, eg_virt, diff_ao, eg_exc, eg_deexc, 1, tc_k, metric_k), 0);
    ASSERT_EQ(gdft_exg_dfk(&bl, 2, 2, 3, 1, 2, 1, 0.25, df_facs, inv_root, eg_occ, eg_virt, diff_ao, eg_exc, eg_deexc, 1, tc_k, metric_k), 0);
    ASSERT_EQ(gdft_exg_dfk(&bl, 2, 2, 3, 1, 0, 1, 0.25, df_facs, inv_root, eg_occ, eg_virt, diff_ao, eg_exc, eg_deexc, 0, tc_k, metric_k), 0);

    /* Spin-flip conv & df (n=2, o_a=1, v_b=2, cnt=2) */
    const double sf_facs[2 * 4] = { 1.0, 0.2, 0.2, 0.5, 0.3, 0.4, 0.4, 0.8 };
    double sf_eri[16] = { 0 };
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++)
            for (int k = 0; k < 2; k++)
                for (int l = 0; l < 2; l++)
                    for (int p = 0; p < 2; p++)
                        sf_eri[((i * 2 + j) * 2 + k) * 2 + l] += sf_facs[p * 4 + i * 2 + j] * sf_facs[p * 4 + k * 2 + l];
    const double sf_ao[2] = { 0.8, 0.6 };
    const double sf_bv[4] = { -0.6, 0.8, 0.8, 0.6 };
    const double sf_ae[1] = { -0.5 };
    const double sf_be[2] = { 0.5, 1.2 };
    double sf_e1[2] = { 0 }, sf_a1[4] = { 0 }, sf_e2[2] = { 0 }, sf_a2[4] = { 0 };
    ASSERT_EQ(gdft_exg_sfconv(&bl, 2, 1, 2, 2, 1, 0.5, sf_eri, sf_ao, sf_bv, sf_ae, sf_be, sf_e1, sf_a1), 0);
    ASSERT_EQ(gdft_exg_sfdf(&bl, 2, 2, 1, 2, 2, 1, 0.5, sf_facs, sf_ao, sf_bv, sf_ae, sf_be, sf_e2, sf_a2), 0);
    ASSERT_NEAR(sf_e1[0], sf_e2[0], 1e-5);
    ASSERT_NEAR(sf_e1[1], sf_e2[1], 1e-5);

    /* NAC DM & atom contraction */
    double nac_sym[9] = { 0 }, nac_out[3] = { 0 };
    ASSERT_EQ(gdft_exg_nacdm(&bl, 3, 0, 2, 1, eg_occ, eg_virt, eg_exc, eg_deexc, nac_sym), 0);
    ASSERT_EQ(gdft_exg_nacdm(&bl, 3, 1, 2, 1, eg_occ, eg_virt, eg_exc, eg_deexc, nac_sym), 0);
    ASSERT_NEAR(nac_sym[0 * 3 + 1], nac_sym[1 * 3 + 0], 1e-6);
    ASSERT_EQ(gdft_exg_nacatm(3, 0, 2.0, ao_atm3, nac_sym, core_d, ovlp_d, nac_out), 0);
    ASSERT_TRUE(isfinite(nac_out[0]));

    /* mo_coul_f with out_b and 2 channels, plus mo_combine_f */
    const int64_t m2[2] = { 1, 1 };
    const double *b2[2] = { b_ov, b_oo };
    const double *tr2[2] = { trial, trial };
    double obuf1[1] = { 0 }, obuf2[1] = { 0 }, bbuf1[1] = { 0 }, bbuf2[1] = { 0 };
    double *oa2[2] = { obuf1, obuf2 }, *ob2[2] = { bbuf1, bbuf2 };
    ASSERT_EQ(gdft_mo_coul(&bl, 2, 1, 2, 1.5, 1, m2, b2, tr2, m2, b2, oa2, m2, b2, ob2), 0);
    ASSERT_NEAR(obuf1[0], bbuf1[0], 1e-6);

    const double c_gaps[3] = { 1.0, 2.0, 3.0 };
    const double c_blk[6] = { 1, 2, 3, 4, 5, 6 };
    const double c_opt[6] = { 0.5, 0.5, 0.5, 1, 1, 1 };
    double c_out[6] = { 0 };
    ASSERT_EQ(gdft_mo_comb(2, 3, 1, c_gaps, c_blk, 1.0, c_opt, 2.0, c_opt, -1.0, c_opt, 0.5, c_opt, c_out), 0);
    ASSERT_NEAR(c_out[0], 1.0 * 1.0 + 2.5 * 0.5, 1e-6);
    ASSERT_EQ(gdft_mo_comb(2, 3, 1, c_gaps, c_blk, 0.0, NULL, 0.0, NULL, 0.0, NULL, 0.0, NULL, c_out), 0);
    ASSERT_NEAR(c_out[0], 1.0, 1e-6);

    return _gdft_nfail ? 1 : 0;
}
