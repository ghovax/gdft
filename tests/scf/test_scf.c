#include "gdft.h"
#include "gdft/gdft_ecp.h"
#include "test.h"
#include "test_blas.h"

/* Staged Integral Acc2E mapper (src/integrals/cosx.c); declared here as test_pcm.c does for gdft_smd_radius. */
double gdft_cosx_pair_tol(const gdft_job *job);
int gdft_sosc_accept(int sosc, int last_sosc, double e_tot, double base, int fails);

int main(void) {
    gdft_blas bl = test_blas();
    /* Symmetric positive definite overlap S (3x3) and Fock F (3x3) */
    const double S[9] = {
        1.0, 0.2, 0.05,
        0.2, 1.0, 0.15,
        0.05, 0.15, 1.0
    };
    const double F[9] = {
        -1.2, -0.3, -0.1,
        -0.3, -0.5, -0.2,
        -0.1, -0.2, 0.4
    };
    double X[9] = { 0 };
    int64_t m = gdft_scf_orth_d(&bl, 3, S, 1e-8, X, NULL);
    ASSERT_EQ(m, 3);

    /* Verify X^T S X == I */
    double SX[9] = { 0 }, XSX[9] = { 0 };
    bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 3, 3, 3, 1.0, S, 3, X, 3, 0.0, SX, 3);
    bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, 3, 3, 3, 1.0, X, 3, SX, 3, 0.0, XSX, 3);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            ASSERT_NEAR(XSX[i * 3 + j], i == j ? 1.0 : 0.0, 1e-10);

    /* Diagonalize F in double */
    double C[9] = { 0 }, E[3] = { 0 };
    ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, F, X, C, E), 0);
    ASSERT_TRUE(E[0] < E[1] && E[1] < E[2]);

    /* Density and orbital gradient at self-consistent Fock orbitals */
    const int64_t occ_idx[1] = { 0 };
    const double occ_wt[1] = { 2.0 };
    double fac[3] = { 0 }, D[9] = { 0 }, err[9] = { 0 };
    gdft_scf_dens_d(&bl, 3, 3, 1, C, occ_idx, occ_wt, fac, D);
    gdft_scf_grad_d(&bl, 1, 3, 3, F, D, S, X, err);
    double max_err = 0.0;
    for (int i = 0; i < 9; i++)
        if (fabs(err[i]) > max_err)
            max_err = fabs(err[i]);
    ASSERT_NEAR(max_err, 0.0, 1e-12);

    /* Float32 path + trace_product + sum_spins + max_abs */
    double S_f[9], F_f[9], X_f[9], C_f[9], E_f[3], D_f[9], fac_f[3];
    for (int i = 0; i < 9; i++) {
        S_f[i] = (double)S[i];
        F_f[i] = (double)F[i];
    }
    ASSERT_EQ(gdft_scf_orth_d(&bl, 3, S_f, 1e-6, X_f, NULL), 3);
    ASSERT_EQ(gdft_scf_diag_f(&bl, 1, 3, 3, F_f, X_f, C_f, E_f), 0);
    const double wt_f[1] = { sqrt(2.0) };
    gdft_scf_dens_f(&bl, 3, 3, 1, C_f, occ_idx, wt_f, fac_f, D_f);
    double nelec = gdft_scf_tr_f(9, D_f, S_f);
    ASSERT_NEAR(nelec, 2.0, 1e-5);
    ASSERT_NEAR(gdft_scf_max_f(9, F_f), 1.2, 1e-6);

    double spin_pair[2 * 4] = { 1, 2, 3, 4, 5, 6, 7, 8 }, spin_sum[4] = { 0 };
    gdft_scf_sspin_f(2, 4, spin_pair, spin_sum);
    ASSERT_NEAR(spin_sum[0], 6.0, 1e-6);
    ASSERT_NEAR(spin_sum[3], 12.0, 1e-6);

    /* Level shift & orth_occ */
    double f_sh[9] = { 0 };
    gdft_scf_lsh_f(&bl, 1, 3, F_f, D_f, S_f, 0.5, 2.0, f_sh);
    for (int i = 0; i < 3; i++)
        for (int j = i + 1; j < 3; j++)
            ASSERT_NEAR(f_sh[i * 3 + j], f_sh[j * 3 + i], 1e-5);

    double C_orth[9] = { 0 };
    ASSERT_EQ(gdft_scf_oocc_f(&bl, 3, 3, 1, C_f, S_f, C_orth), 0);

    /* Triangular transpose multiply: X <- R^T * X */
    const double R2[4] = { 2.0, 3.0, 0.0, 4.0 };
    double X2[4] = { 1.0, 2.0, 5.0, 6.0 };
    ASSERT_EQ(gdft_tri_tmul(&bl, 2, 2, R2, 1, X2), 0);
    ASSERT_NEAR(X2[0], 2.0, 1e-12);
    ASSERT_NEAR(X2[1], 4.0, 1e-12);
    ASSERT_NEAR(X2[2], 3.0 * 1.0 + 4.0 * 5.0, 1e-12);
    ASSERT_NEAR(X2[3], 3.0 * 2.0 + 4.0 * 6.0, 1e-12);

    /* DIIS extrapolation */
    double v0[3] = { 1.0, 2.0, 3.0 }, v1[3] = { 2.0, 4.0, 6.0 };
    double e0[3] = { 1.0, 0.0, 0.0 }, e1[3] = { -1.0, 0.0, 0.0 };
    const double *vs[2] = { v0, v1 }, *es[2] = { e0, e1 };
    double vout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 3, 3, vs, es, vout), 0);
    ASSERT_NEAR(vout[0], 1.5, 1e-12); /* healthy path: pure Pulay to eigendecomposition accuracy */
    ASSERT_NEAR(vout[1], 3.0, 1e-10);
    ASSERT_NEAR(vout[2], 4.5, 1e-10);
    /* Float DIIS, grad_f (nspin=2), diag_f/d (nspin=2), orth_occ_f (occ=0) */
    double fv0[3] = { 1.0, 2.0, 3.0 }, fv1[3] = { 2.0, 4.0, 6.0 };
    double fe0[3] = { 1.0, 0.0, 0.0 }, fe1[3] = { -1.0, 0.0, 0.0 };
    const double *fvs[2] = { fv0, fv1 }, *fes[2] = { fe0, fe1 };
    double fvout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_cmax_d(&bl, 2, 3, 3, fvs, fes, 10.0, fvout), 0);
    ASSERT_NEAR(fvout[0], 1.5, 1e-5);

    /* DIIS with collinear errors takes the small-eigenvalue cutoff path and stays finite */
    double w0[3] = { 1.0, 0.0, 0.0 }, w1[3] = { 0.0, 1.0, 0.0 };
    double q0[3] = { 1.0, 0.0, 0.0 }, q1[3] = { 1.0 + 1e-13, 0.0, 0.0 };
    const double *ws2[2] = { w0, w1 }, *qs2[2] = { q0, q1 };
    double wout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 3, 3, ws2, qs2, wout), 0);
    ASSERT_TRUE(isfinite(wout[0]) && isfinite(wout[1]) && isfinite(wout[2]));
    /* Single-vector DIIS is a passthrough */
    const double *ws1[1] = { w0 };
    const double *qs1[1] = { q0 };
    double wout1[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_d(&bl, 1, 3, 3, ws1, qs1, wout1), 0);
    ASSERT_NEAR(wout1[0], 1.0, 1e-12);

    /* DIIS step-restriction pin: near-redundant history drives uncapped weights past the cap
     * (cmax ~ 153 here); the capped step must satisfy |out - v_last| <= CMAX * span, which the
     * uncapped extrapolation (~187 from v2) violates. Holds for any LAPACK eigendecomposition. */
    double c0[3] = { -0.5163, -0.3374, -1.1608 }, c1[3] = { -0.1251, 0.2004, -1.2827 },
           c2[3] = { -0.9190, -0.8745, -1.0470 };
    double d0[3] = { 1.0, 0.0, 0.0 }, d1[3] = { 0.0, 1.0, 0.0 }, d2[3] = { 0.0, 0.0, 1.0 };
    const double *cvs[3] = { d0, d1, d2 }, *ces[3] = { c0, c1, c2 };
    double cout[3] = { 0 };
    ASSERT_EQ(gdft_scf_diis_d(&bl, 3, 3, 3, cvs, ces, cout), 0);
    ASSERT_TRUE(isfinite(cout[0]) && isfinite(cout[1]) && isfinite(cout[2]));
    double cspan = 0.0, coutd = 0.0;
    for (int k = 0; k < 3; k++) {
        cspan += fabs(d0[k] - d2[k]) + fabs(d1[k] - d2[k]);
        coutd += (cout[k] - d2[k]) * (cout[k] - d2[k]);
    }
    ASSERT_TRUE(coutd <= 16.0 * cspan * cspan + 1e-9);

    /* DIIS fixed-point loop pin on x = cos(x): converges in a handful of steps (solver metric:
     * well under 30), recorded for the gate; the residual stream shows at most one re-ascent
     * through the smear band, pinning loop stability against toggle/oscillation regressions. */
    double px[2] = { 0.5, 0.5 + (cos(0.5) - 0.5) }, pe[2];
    pe[0] = cos(px[0]) - px[0];
    pe[1] = cos(px[1]) - px[1];
    double trail[32];
    int ntr = 0, nit = 0;
    for (; nit < 30; nit++) {
        const double *vx[2] = { px, px + 1 };
        const double *ve[2] = { pe, pe + 1 };
        double nx = 0.0;
        ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 1, 1, vx, ve, &nx), 0);
        px[0] = px[1];
        pe[0] = pe[1];
        px[1] = nx;
        pe[1] = cos(nx) - nx;
        if (ntr < 32)
            trail[ntr++] = fabs(pe[1]);
        if (fabs(pe[1]) < 1e-10)
            break;
    }
    printf("[scf-it] diis-cos-loop iters=%d residual=%.3e\n", nit + 1, fabs(pe[1]));
    ASSERT_TRUE(nit < 30);
    ASSERT_TRUE(nit + 1 <= 8); /* lengthening tripwire: verified 4, 2x margin for LAPACK spread */
    ASSERT_NEAR(px[1], 0.7390851332151607, 1e-8);
    int nrec = 0, was_low = 0;
    for (int k = 0; k < ntr; k++) {
        if (trail[k] < 5e-4)
            was_low = 1;
        else if (trail[k] > 1e-3 && was_low) {
            nrec++;
            was_low = 0;
        }
    }
    ASSERT_TRUE(nrec <= 1);

    /* Second routine fixed-point pin: linear contraction x = 0.5x + 0.25 (x* = 0.5); DIIS solves linear
     * problems in a step or two. Records its count like the cos loop; both stay far under the 30 cap. */
    double lx[2] = { 0.0, 0.25 }, le[2];
    le[0] = 0.5 * lx[0] + 0.25 - lx[0];
    le[1] = 0.5 * lx[1] + 0.25 - lx[1];
    int ltr = 0;
    for (; ltr < 30; ltr++) {
        const double *vx[2] = { lx, lx + 1 };
        const double *ve[2] = { le, le + 1 };
        double nx = 0.0;
        ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 1, 1, vx, ve, &nx), 0);
        lx[0] = lx[1];
        le[0] = le[1];
        lx[1] = nx;
        le[1] = 0.5 * nx + 0.25 - nx;
        if (fabs(le[1]) < 1e-12)
            break;
    }
    printf("[scf-it] diis-lin-loop iters=%d residual=%.3e\n", ltr + 1, fabs(le[1]));
    ASSERT_TRUE(ltr < 30);
    ASSERT_TRUE(ltr + 1 <= 4);
    ASSERT_NEAR(lx[1], 0.5, 1e-9);

    /* SCRF external-iteration hookup (src/drv/scf.c feeds each PCM cycle's charge/polarization residuals
     * to gdft_solv_extit_done with the staged job fields): a mock coupled cycle with geometrically
     * contracting residuals must terminate through the stop, not run to the cap. A hookup that never
     * consults the stop (always-continue) runs to the cap unconverged; one stuck shut (always-done)
     * stops before any contraction; both fail here. */
    double mdq = 1e-2, mdp = 1e-2;
    int mcy = 0, mdone = 0;
    for (; mcy < 50 && !mdone; mcy++) {
        mdq *= 0.3;
        mdp *= 0.25;
        mdone = gdft_solv_extit_done(mcy, 0, mdq, 0.0, mdp, 0.0);
    }
    printf("[scf-it] mock-extit cycles=%d done=%d\n", mcy, mdone);
    ASSERT_TRUE(mdone && mcy >= 2 && mcy < 50);
    /* staged 0-fields are exactly the engine defaults */
    ASSERT_EQ(gdft_solv_extit_done(mcy, 0, mdq, 0.0, mdp, 0.0),
        gdft_solv_extit_done(mcy, 50, mdq, 1e-8, mdp, 1e-8));
    /* explicitly staged caps and thresholds steer */
    ASSERT_EQ(gdft_solv_extit_done(4, 5, 1.0, 1e-8, 1.0, 1e-8), 1);
    ASSERT_EQ(gdft_solv_extit_done(0, 50, 1e-5, 1e-4, 1e-5, 1e-4), 1);
    ASSERT_EQ(gdft_solv_extit_done(0, 50, 1e-3, 1e-4, 1e-3, 1e-4), 0);

    /* Integral Acc2E mapper: 0 stages the engine default bit-identically; a staged value passes through
     * measurably. Fail-if-unread: if the SCF call site stopped consulting job->int_acc2e through this
     * mapper, the default-identity below breaks. */
    gdft_job jq = { 0 };
    ASSERT_NEAR(gdft_cosx_pair_tol(&jq), 1e-12, 0.0);
    jq.int_acc2e = 1e-9;
    ASSERT_NEAR(gdft_cosx_pair_tol(&jq), 1e-9, 0.0);

    /* sosc acceptance gate (mock-level regression pin for the coronene class): EDIIS must never accept an
     * energy-increasing step. No evidence -> no diversion; fresh evidence diverts; a diverted step that
     * failed to recover to its take-point energy vetoes re-diversion (falls back to plain DIIS) instead of
     * compounding model error across macro iterations. Exact-equality recovery re-arms; a non-finite
     * current energy cannot veto (the run is already dead). */
    ASSERT_EQ(gdft_sosc_accept(0, 0, -75.0, -76.0, 0), 0);
    ASSERT_EQ(gdft_sosc_accept(0, 1, -76.0, -76.0, 0), 0);
    ASSERT_EQ(gdft_sosc_accept(1, 0, -75.0, -76.0, 0), 1);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -76.5, -76.0, 0), 1);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -76.0, -76.0, 0), 1);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -75.5, -76.0, 0), 0);
    ASSERT_EQ(gdft_sosc_accept(1, 1, strtod("NAN", NULL), 1.0, 0), 1); /* non-finite cannot veto */
    /* Veto latch: one veto still allows (fails=1), two vetoes kill the diversion for the rest of the
     * grid regime even on fresh evidence or improvement - a repeated demonstrated failure falls back
     * to proven machinery instead of compounding. */
    ASSERT_EQ(gdft_sosc_accept(1, 1, -77.0, -76.0, 1), 1);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -74.0, -76.0, 1), 0);
    ASSERT_EQ(gdft_sosc_accept(1, 0, -80.0, -76.0, 2), 0);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -77.0, -76.0, 2), 0);
    printf("[scf-it] sosc-accept veto=%d allow=%d dead=%d\n", gdft_sosc_accept(1, 1, -75.5, -76.0, 0),
        gdft_sosc_accept(1, 1, -76.5, -76.0, 0), gdft_sosc_accept(1, 0, -80.0, -76.0, 2));

    /* ECPAcc kernel: tighter screen drops weak radial shells measurably (|1e-9|,|1e-6|,|1| kept at 1e-12;
     * only |1| survives 1e-6, since the comparison is strict). */
    double erad[4] = { 0.5, 1.0, 2.0, 4.0 }, erwt[4] = { 1.0, 1.0, 1.0, 1.0 };
    double eloc[4] = { 1e-13, 1e-9, 1e-6, 1.0 }, eproj[4] = { 0.0, 0.0, 0.0, 0.0 };
    double eshr[4], eshw[4], elstr[4], estr[4];
    int8_t eact[4];
    ASSERT_EQ(gdft_ecp_act(erad, erwt, 4, eloc, eproj, 1, 1e-12, eshr, eshw, elstr, eact, estr, 1), 3);
    ASSERT_EQ(gdft_ecp_act(erad, erwt, 4, eloc, eproj, 1, 1e-6, eshr, eshw, elstr, eact, estr, 1), 1);

    /* BasisTransform kernel: the LINDEP tolerance decides whether the near-null direction (eigenvalue
     * 5e-10) survives orthogonalization. */
    const double olt[4] = { 1.0, 1.0 - 5e-10, 1.0 - 5e-10, 1.0 };
    double ox[4] = { 0.0, 0.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_scf_orth_d(&bl, 2, olt, 1e-7, ox, NULL), 1);
    ASSERT_EQ(gdft_scf_orth_d(&bl, 2, olt, 1e-12, ox, NULL), 2);
    ASSERT_NEAR(fvout[1], 3.0, 1e-5);

    const double fock2f[8] = { 1.0, 0.2, 0.2, 2.0, 0.5, -0.1, -0.1, 1.5 };
    const double x2f[8] = { 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0 };
    const double ovlp2f[4] = { 1.0, 0.0, 0.0, 1.0 };
    const double dm2f[8] = { 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0 };
    double coeff2f[8] = { 0 }, evals2f[4] = { 0 }, grad2f[8] = { 0 };
    ASSERT_EQ(gdft_scf_diag_f(&bl, 2, 2, 2, fock2f, x2f, coeff2f, evals2f), 0);
    ASSERT_TRUE(evals2f[0] < evals2f[1] && evals2f[2] < evals2f[3]);
    gdft_scf_grad_f(&bl, 2, 2, 2, fock2f, dm2f, ovlp2f, x2f, grad2f);
    ASSERT_NEAR(grad2f[0], 0.0, 1e-6);
    ASSERT_NEAR(grad2f[1], -0.2, 1e-5);
    ASSERT_NEAR(grad2f[2], 0.2, 1e-5);

    const double fock2d[8] = { 1.0, 0.2, 0.2, 2.0, 0.5, -0.1, -0.1, 1.5 };
    const double x2d[8] = { 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0 };
    double coeff2d[8] = { 0 }, evals2d[4] = { 0 };
    ASSERT_EQ(gdft_scf_diag_d(&bl, 2, 2, 2, fock2d, x2d, coeff2d, evals2d), 0);
    ASSERT_TRUE(evals2d[0] < evals2d[1] && evals2d[2] < evals2d[3]);

    double orth0[4] = { 0 };
    ASSERT_EQ(gdft_scf_oocc_f(&bl, 2, 2, 0, x2f, ovlp2f, orth0), 0);
    ASSERT_NEAR(orth0[0], 1.0, 1e-6);

    /* ROKS effective Fock & gradient (n=3, m=3, closed=1, open_stop=2) */
    const double fa3[9] = { 1.0, 0.1, 0.2, 0.1, 2.0, 0.3, 0.2, 0.3, 3.0 };
    const double fb3[9] = { 1.2, 0.2, 0.1, 0.2, 2.5, 0.4, 0.1, 0.4, 3.2 };
    const double id3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    double eff3[9] = { 0 }, roks_err[9] = { 0 };
    gdft_scf_roks_f(&bl, 3, 3, 1, 2, fa3, fb3, id3, id3, id3, eff3, roks_err);
    for (int i = 0; i < 3; i++) {
        ASSERT_NEAR(roks_err[i * 3 + i], 0.0, 1e-6);
        for (int j = 0; j < i; j++) {
            ASSERT_NEAR(eff3[i * 3 + j], eff3[j * 3 + i], 1e-6);
            ASSERT_NEAR(roks_err[i * 3 + j], -roks_err[j * 3 + i], 1e-6);
        }
    }

    /* DF exchange (gdft_df_ex_f) */
    const double df_facs[8] = { 1.0, 0.0, 0.0, 0.5, 0.0, 1.0, 1.0, 0.0 };
    const double df_c[2] = { 1.0, 1.0 };
    double df_ex[4] = { 0 };
    ASSERT_EQ(gdft_df_ex_f(&bl, 2, 2, 1, df_facs, df_c, 1, 1, df_ex), 0);
    ASSERT_NEAR(df_ex[0], 2.0, 1e-5);
    ASSERT_NEAR(df_ex[1], 1.5, 1e-5);
    ASSERT_NEAR(df_ex[3], 1.25, 1e-5);

    /* COSX vecs, acc, sym, scr_pairs */
    const int64_t cosx_idx[2] = { 0, 1 };
    const double cosx_vals[6] = { 1.0, 0.5, 0.2, 0.1, 1.0, 0.3 };
    const double cosx_df[6] = { 0.8, 0.4, 0.1, 0.2, 0.9, 0.4 };
    const double cosx_wts[3] = { 0.5, 0.5, 0.5 };
    double cosx_vecs[2 * 2 * 2 * 3] = { 0 };
    gdft_cosx_vecs(&bl, 2, 2, 2, 3, dm2f, cosx_idx, cosx_vals, cosx_df, cosx_vecs);
    double cosx_out[8] = { 0 };
    gdft_cosx_acc(&bl, 2, 2, 2, 3, cosx_idx, cosx_vals, cosx_df, cosx_wts, cosx_vecs, cosx_out);
    gdft_cosx_sym(2, 2, cosx_out);
    ASSERT_NEAR(cosx_out[1], cosx_out[2], 1e-6);
    const int64_t fn_sh[2] = { 0, 1 }, sh0[3] = { 0, 0, 1 }, sh1[3] = { 0, 1, 1 };
    const double pbounds[4] = { 1.0, 0.5, 0.5, 1.0 }; /* (nshells, nshells) */
    int64_t kept0[3] = { 0 }, kept1[3] = { 0 };
    int64_t nkept = gdft_cosx_pairs(4, 2, 3, cosx_vecs, 2, fn_sh, 3, sh0, sh1, pbounds, 1e-4, kept0, kept1);
    ASSERT_TRUE(nkept > 0 && nkept <= 3);

    /* sum_spins nspin=0 branch */
    double sum_dummy[4] = { 1.0, 2.0, 3.0, 4.0 };
    gdft_scf_sspin_f(0, 4, sum_dummy, sum_dummy);
    ASSERT_NEAR(sum_dummy[0], 1.0, 1e-6);

    /* Oscillatory fixed-point pin (stretched-bond proxy: the error flips sign each cycle, the
     * DIIS failure mode of dissociating UHF). Map f(x) = -x + 0.5 (x* = 0.25) is exactly linear,
     * so 2-vector Pulay nails it in a step or two; the count and the point are pinned like the
     * cos/linear loops above, with the same [scf-it] record. */
    double qx[2] = { 0.0, 0.5 }, qe[2];
    qe[0] = -qx[0] + 0.5 - qx[0];
    qe[1] = -qx[1] + 0.5 - qx[1];
    int qtr = 0;
    for (; qtr < 30; qtr++) {
        const double *vx[2] = { qx, qx + 1 };
        const double *ve[2] = { qe, qe + 1 };
        double nx = 0.0;
        ASSERT_EQ(gdft_scf_diis_d(&bl, 2, 1, 1, vx, ve, &nx), 0);
        qx[0] = qx[1];
        qe[0] = qe[1];
        qx[1] = nx;
        qe[1] = -nx + 0.5 - nx;
        if (fabs(qe[1]) < 1e-12)
            break;
    }
    printf("[scf-it] diis-osc-loop iters=%d residual=%.3e\n", qtr + 1, fabs(qe[1]));
    ASSERT_TRUE(qtr < 30);
    ASSERT_TRUE(qtr + 1 <= 4);
    ASSERT_NEAR(qx[1], 0.25, 1e-9);

    /* Level shift, UHF two-channel form: symmetric inputs must remain Hermitian per channel. */
    double f2ch[18], d2ch[18] = { 0 }, sov3[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 }, o2ch[18] = { 0 };
    for (int i = 0; i < 18; i++)
        f2ch[i] = (double)(i + 1) * 0.1;
    for (int sch = 0; sch < 2; sch++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < i; j++)
                f2ch[sch * 9 + j * 3 + i] = f2ch[sch * 9 + i * 3 + j];
    gdft_scf_lsh_f(&bl, 2, 3, f2ch, d2ch, sov3, 0.5, 2.0, o2ch);
    for (int sch = 0; sch < 2; sch++)
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < i; j++)
                ASSERT_NEAR(o2ch[sch * 9 + i * 3 + j], o2ch[sch * 9 + j * 3 + i], 1e-6);
    for (int i = 0; i < 18; i++)
        ASSERT_NEAR(o2ch[i], f2ch[i] + ((i % 9) % 4 == 0 ? 0.5 : 0.0), 1e-6);

    /* ROKS all-open partition (closed=0: high-spin-atom kernel analog with no closed shell).
     * The effective Fock stays symmetric and the orbital gradient vanishes bit-identically. */
    double ropen_eff[9] = { 0 }, ropen_err[9] = { 0 };
    gdft_scf_roks_f(&bl, 3, 3, 0, 3, fa3, fb3, id3, id3, id3, ropen_eff, ropen_err);
    for (int i = 0; i < 3; i++) {
        ASSERT_NEAR(ropen_err[i * 3 + i], 0.0, 1e-6);
        for (int j = 0; j < i; j++) {
            ASSERT_NEAR(ropen_eff[i * 3 + j], ropen_eff[j * 3 + i], 1e-6);
            ASSERT_NEAR(ropen_err[i * 3 + j], 0.0, 1e-6);
            ASSERT_NEAR(ropen_err[j * 3 + i], 0.0, 1e-6);
        }
    }

    /* Fractional-occupation density (sqrt weights): tr(D * S) reproduces electron count exactly. */
    const int64_t focc_idx[2] = { 0, 1 };
    const double focc_wt[2] = { 1.2247448713915892, 0.7071067811865476 }; /* sqrt(1.5), sqrt(0.5) */
    double ffac[6] = { 0 }, fdens[9] = { 0 }, fne = 0.0;
    gdft_scf_dens_d(&bl, 3, 3, 2, C, focc_idx, focc_wt, ffac, fdens);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            fne += fdens[i * 3 + j] * S[i * 3 + j];
    ASSERT_NEAR(fne, 2.0, 1e-10);

    /* Ill-conditioned 8-vector DIIS history pruning: nearly collinear error vectors must not
     * produce NaN/Inf or blow up the extrapolated step. */
    double ill_f[8], ill_e[8];
    const double *ill_fp[8], *ill_ep[8];
    for (int i = 0; i < 8; i++) {
        ill_f[i] = 1.0 + 1e-8 * (double)i;
        ill_e[i] = 1e-7 * (1.0 + 1e-9 * (double)i);
        ill_fp[i] = &ill_f[i];
        ill_ep[i] = &ill_e[i];
    }
    double ill_out = 0.0;
    ASSERT_EQ(gdft_scf_diis_d(&bl, 8, 1, 1, ill_fp, ill_ep, &ill_out), 0);
    ASSERT_TRUE(isfinite(ill_out));
    ASSERT_TRUE(fabs(ill_out - 1.0) < 1e-4);

    /* Unshifted gap invariance under level shift: for a converged density D = C_occ C_occ^T,
     * F_sh = F + b*(S - S D S/occ) shifts virtual eigenvalues by +b while leaving occupied
     * eigenvalues and eigenvectors unchanged, so (eps_sh[lumo] - eps_sh[homo] - b) == true_gap. */
    double f_conv[9] = { -1.0, 0.0, 0.0, 0.0, 0.015, 0.0, 0.0, 0.0, 0.5 };
    double d_conv[9] = { 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
    double f_sh_in[9], d_sh_in[9], s_sh_in[9], f_sh_out[9];
    for (int i = 0; i < 9; i++) {
        f_sh_in[i] = (double)f_conv[i];
        d_sh_in[i] = (double)d_conv[i];
        s_sh_in[i] = (double)id3[i];
    }
    gdft_scf_lsh_f(&bl, 1, 3, f_sh_in, d_sh_in, s_sh_in, 0.35, 2.0, f_sh_out);
    double f_sh_d[9], c_sh_d[9], e_sh_d[3];
    for (int i = 0; i < 9; i++)
        f_sh_d[i] = (double)f_sh_out[i];
    const double id3_d[9] = { 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, f_sh_d, id3_d, c_sh_d, e_sh_d), 0);
    ASSERT_NEAR(e_sh_d[0], -1.0, 1e-6);
    ASSERT_NEAR((e_sh_d[1] - e_sh_d[0]) - 0.35, 1.015, 1e-6);

    /* sosc_accept gate: allows clean take, vetoes upward energy step, latches dead at 2 fails. */
    ASSERT_EQ(gdft_sosc_accept(1, 0, -10.0, -9.0, 0), 1);
    ASSERT_EQ(gdft_sosc_accept(1, 1, -9.5, -10.0, 0), 0);
    ASSERT_EQ(gdft_sosc_accept(1, 0, -10.0, -9.0, 2), 0);

    /* Adversarial in-memory SCF stress: near-singular collinear DIIS + negative-gap level shift. */
    {
        double col_f[8], col_e[8];
        const double *col_fp[8], *col_ep[8];
        for (int i = 0; i < 8; i++) {
            col_f[i] = -2.5 + 1e-11 * (double)i;
            col_e[i] = 1e-9 * (1.0 + 1e-10 * (double)i);
            col_fp[i] = &col_f[i];
            col_ep[i] = &col_e[i];
        }
        double col_out = 0.0;
        ASSERT_EQ(gdft_scf_diis_d(&bl, 8, 1, 1, col_fp, col_ep, &col_out), 0);
        ASSERT_TRUE(isfinite(col_out) && fabs(col_out + 2.5) < 1e-4);

        /* Negative-gap 3x3 Fock matrix shifted by b=0.35 restores positive gap > 0.30. */
        double f_neg[9] = { -0.50, 0.0, 0.0, 0.0, -0.55, 0.0, 0.0, 0.0, 0.40 };
        double d_neg[9] = { 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        double s_id[9] = { 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0 };
        double f_neg_out[9];
        gdft_scf_lsh_f(&bl, 1, 3, f_neg, d_neg, s_id, 0.35, 2.0, f_neg_out);
        double fn_d[9], cn_d[9], en_d[3];
        for (int i = 0; i < 9; i++)
            fn_d[i] = (double)f_neg_out[i];
        ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, fn_d, id3_d, cn_d, en_d), 0);
        ASSERT_TRUE(en_d[1] - en_d[0] > 0.25);
    }

    /* SP2 density-matrix purification vs dsyevd reference (idempotency, trace, < 1e-11 parity). */
    {
        double F_orth[9] = { 0 }, tmp_fx[9] = { 0 }, P_sp2[9] = { 0 }, P_ref[9] = { 0 };
        bl.dgemm(ROW_MAJOR, NO_TRANS, NO_TRANS, 3, 3, 3, 1.0, F, 3, X, 3, 0.0, tmp_fx, 3);
        bl.dgemm(ROW_MAJOR, TRANS, NO_TRANS, 3, 3, 3, 1.0, X, 3, tmp_fx, 3, 0.0, F_orth, 3);
        int sp2_it = 0;
        ASSERT_EQ(gdft_scf_purify_sp2_d(&bl, 3, 1, F_orth, P_sp2, 80, 1e-12, &sp2_it), 0);
        ASSERT_TRUE(sp2_it > 0 && sp2_it < 40);
        /* Reference P_ref = C_orth_occ * C_orth_occ^T from dsyevd */
        double C_o[9] = { 0 }, E_o[3] = { 0 };
        ASSERT_EQ(gdft_scf_diag_d(&bl, 1, 3, 3, F_orth, id3_d, C_o, E_o), 0);
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                P_ref[i * 3 + j] = C_o[i * 3 + 0] * C_o[j * 3 + 0];
        double sp2_diff = 0.0, sp2_tr = 0.0;
        for (int i = 0; i < 3; i++) {
            sp2_tr += P_sp2[i * 3 + i];
            for (int j = 0; j < 3; j++)
                sp2_diff = fmax(sp2_diff, fabs(P_sp2[i * 3 + j] - P_ref[i * 3 + j]));
        }
        ASSERT_NEAR(sp2_tr, 1.0, 1e-11);
        ASSERT_TRUE(sp2_diff < 1e-11);
    }

    /* NUMA first-touch parallel zero/fill helper */
    {
        double *nbuf = malloc(8192 * sizeof(double));
        ASSERT_TRUE(nbuf != NULL);
        gdft_numa_fill(nbuf, 8192, 3.25, 2);
        ASSERT_NEAR(nbuf[0], 3.25, 1e-15);
        ASSERT_NEAR(nbuf[8191], 3.25, 1e-15);
        gdft_numa_zero(nbuf, 8192, 2);
        ASSERT_NEAR(nbuf[0], 0.0, 1e-15);
        ASSERT_NEAR(nbuf[4096], 0.0, 1e-15);
        ASSERT_NEAR(nbuf[8191], 0.0, 1e-15);
        free(nbuf);
    }

    /* Parity C11 kernels: gdft_scf_rdm2_rhf, gdft_scf_rdm2_uhf, gdft_scf_energy_elec, gdft_scf_orb_grad */
    {
        const double dm1[4] = { 1.2, 0.3, 0.3, 0.8 };
        double dm2[16] = { 0 };
        ASSERT_EQ(gdft_scf_rdm2_rhf(2, dm1, dm2, 2), 0);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 2; k++)
                    for (int l = 0; l < 2; l++) {
                        double ref = dm1[i * 2 + j] * dm1[k * 2 + l] - 0.5 * dm1[i * 2 + l] * dm1[j * 2 + k];
                        ASSERT_NEAR(dm2[((i * 2 + j) * 2 + k) * 2 + l], ref, 1e-14);
                    }
        ASSERT_EQ(gdft_scf_rdm2_rhf(-1, dm1, dm2, 1), -1);
        ASSERT_EQ(gdft_scf_rdm2_rhf(2, NULL, dm2, 1), -1);

        const double dm1b[4] = { 0.7, -0.1, -0.1, 0.5 };
        double aa[16] = { 0 }, ab[16] = { 0 }, bb[16] = { 0 };
        ASSERT_EQ(gdft_scf_rdm2_uhf(2, dm1, dm1b, aa, ab, bb, 2), 0);
        for (int i = 0; i < 2; i++)
            for (int j = 0; j < 2; j++)
                for (int k = 0; k < 2; k++)
                    for (int l = 0; l < 2; l++) {
                        int idx = ((i * 2 + j) * 2 + k) * 2 + l;
                        ASSERT_NEAR(aa[idx], dm1[i * 2 + j] * dm1[k * 2 + l] - dm1[i * 2 + l] * dm1[j * 2 + k], 1e-14);
                        ASSERT_NEAR(ab[idx], dm1[i * 2 + j] * dm1b[k * 2 + l], 1e-14);
                        ASSERT_NEAR(bb[idx], dm1b[i * 2 + j] * dm1b[k * 2 + l] - dm1b[i * 2 + l] * dm1b[j * 2 + k], 1e-14);
                    }
        ASSERT_EQ(gdft_scf_rdm2_uhf(2, dm1, NULL, aa, ab, bb, 1), -1);

        const double h1e[4] = { -1.5, 0.2, 0.2, -0.9 };
        const double va[4] = { 0.6, 0.1, 0.1, 0.4 };
        const double vb[4] = { 0.5, -0.05, -0.05, 0.3 };
        double e1 = 0.0, e2 = 0.0;
        ASSERT_EQ(gdft_scf_energy_elec(2, 0, dm1, NULL, h1e, va, NULL, &e1, &e2), 0);
        ASSERT_NEAR(e1, -1.5 * 1.2 + 0.2 * 0.3 + 0.2 * 0.3 - 0.9 * 0.8, 1e-14);
        ASSERT_NEAR(e2, 0.5 * (0.6 * 1.2 + 0.1 * 0.3 + 0.1 * 0.3 + 0.4 * 0.8), 1e-14);
        ASSERT_EQ(gdft_scf_energy_elec(2, 1, dm1, dm1b, h1e, va, vb, &e1, &e2), 0);
        double e1_u = (-1.5 * (1.2 + 0.7) + 0.2 * (0.3 - 0.1) + 0.2 * (0.3 - 0.1) - 0.9 * (0.8 + 0.5));
        double e2_u = 0.5 * ((0.6 * 1.2 + 0.1 * 0.3 + 0.1 * 0.3 + 0.4 * 0.8) + (0.5 * 0.7 - 0.05 * (-0.1) - 0.05 * (-0.1) + 0.3 * 0.5));
        ASSERT_NEAR(e1, e1_u, 1e-14);
        ASSERT_NEAR(e2, e2_u, 1e-14);
        ASSERT_EQ(gdft_scf_energy_elec(2, 1, dm1, NULL, h1e, va, vb, &e1, &e2), -1);

        const double c_occ[2] = { 0.8, 0.6 };
        const double c_virt[2] = { -0.6, 0.8 };
        double grad[1] = { 0.0 };
        ASSERT_EQ(gdft_scf_orb_grad(2, 1, 1, c_occ, c_virt, h1e, &bl, grad), 0);
        double fc0 = h1e[0] * 0.8 + h1e[1] * 0.6;
        double fc1 = h1e[2] * 0.8 + h1e[3] * 0.6;
        ASSERT_NEAR(grad[0], 2.0 * (-0.6 * fc0 + 0.8 * fc1), 1e-14);
        ASSERT_EQ(gdft_scf_orb_grad(2, 1, 1, c_occ, c_virt, h1e, NULL, grad), -1);
    }

    return _gdft_nfail ? 1 : 0;
}
