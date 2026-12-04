#include "gdft.h"
#include "test.h"
#include <math.h>
#include <string.h>

typedef struct {
    const double *ctrs;
    const int64_t *atoms, *lmom;
    const int64_t *prim0, *nprim, *c0, *nctr;
    const double *expn, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const double *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nao, nmono_tot;
    double exp_cut;
} bas_rec_t;

int main(void) {
    /* 2 s-shells on 2 atoms: atom 0 at (0,0,0) alpha=1.0, atom 1 at (2,0,0) alpha=0.5 */
    const double ctrs[6] = { 0.0, 0.0, 0.0, 2.0, 0.0, 0.0 };
    const int64_t atoms[2] = { 0, 1 };
    const int64_t lmom[2] = { 0, 0 };
    const int64_t prim0[2] = { 0, 1 };
    const int64_t nprim[2] = { 1, 1 };
    const int64_t c0[2] = { 0, 1 };
    const int64_t nctr[2] = { 1, 1 };
    const double expn[2] = { 1.0, 0.5 };
    const double coeffs[2] = { 1.0, 1.0 };
    const double min_exp[2] = { 1.0, 0.5 };
    const int64_t fn0[2] = { 0, 1 };
    const int64_t nfn[2] = { 1, 1 };
    /* Monomial table for l=0..1: nmono[0]=1, nmono[1]=4 (1, x, y, z) */
    const int64_t nmono[2] = { 4, 4 };
    const int64_t mpow[12] = { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const int64_t row_offs[2] = { 0, 1 };
    const int64_t term0[5] = { 0, 1, 2, 3, 4 };
    const double term_c[4] = { 1.0, 1.0, 1.0, 1.0 };
    const int64_t term_mono[4] = { 0, 1, 2, 3 };
    const int64_t term_nr[4] = { 0, 1, 1, 1 };

    bas_rec_t rec = {
        ctrs, atoms, lmom, prim0, nprim, c0, nctr,
        expn, coeffs, min_exp, fn0, nfn, nmono, mpow,
        row_offs, term0, term_c, term_mono, term_nr,
        2, 2, 4, 30.0
    };

    void *plan = gdft_bas_new(&rec, 1, 0);
    ASSERT_TRUE(plan != NULL);

    /* 3 points */
    const double pts[9] = { 0.0, 0.0, 0.0, 1.0, 0.5, -0.5, 2.0, 0.0, 0.0 };
    int64_t nact = gdft_bas_scr(plan, pts, 3);
    ASSERT_EQ(nact, 2);
    const int64_t *sh = gdft_bas_sh(plan);
    const int64_t *fns = gdft_bas_fn(plan);
    ASSERT_EQ(sh[0], 0);
    ASSERT_EQ(sh[1], 1);
    ASSERT_EQ(fns[0], 0);
    ASSERT_EQ(fns[1], 1);
    ASSERT_EQ(gdft_bas_maxatm(plan), 1);

    /* Eval: out layout is (ncomp, nact, width) where ncomp = 4 for order 1 */
    double out[4 * 2 * 3] = { 0 };
    ASSERT_EQ(gdft_bas_eval(plan, pts, 3, 3, 1, out), 0);

    /* Projection check */
    const int64_t splits[4 * 2] = { 0, -1, 0, -1, 1, -1, 2, -1 };
    const double grad[2 * 3] = { 1.0, 1.0, 1.0, 1.0, 1.0, 1.0 };
    double proj[3 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_proj(plan, pts, 3, 3, splits, 1, grad, NULL, NULL, NULL, 0, 1, proj), 0);
    for (int s = 0; s < 2; s++) {
        double exp_x = 0.0;
        for (int p = 0; p < 3; p++)
            exp_x += out[(0 * 2 + s) * 3 + p] + out[(1 * 2 + s) * 3 + p];
        ASSERT_NEAR(proj[0 * 2 + s], exp_x, 1e-5);
    }

    /* Contracted s-shell (Gen-style): value and gradient match the primitive sum. */
    const double cctrs[3] = { 0.0, 0.0, 0.0 };
    const int64_t catoms[1] = { 0 };
    const int64_t clmom[1] = { 0 };
    const int64_t cprim0[1] = { 0 };
    const int64_t cnprim[1] = { 2 };
    const int64_t cc0[1] = { 0 };
    const int64_t cnctr[1] = { 1 };
    const double cexpn[2] = { 1.0, 0.5 };
    const double ccoeffs[2] = { 0.6, 0.4 };
    const double cmin_exp[1] = { 0.5 };
    const int64_t cfn0[1] = { 0 };
    const int64_t cnfn[1] = { 1 };
    bas_rec_t crec = {
        cctrs, catoms, clmom, cprim0, cnprim, cc0, cnctr,
        cexpn, ccoeffs, cmin_exp, cfn0, cnfn, nmono, mpow,
        row_offs, term0, term_c, term_mono, term_nr,
        1, 1, 4, 30.0
    };
    void *cplan = gdft_bas_new(&crec, 1, 0);
    ASSERT_TRUE(cplan != NULL);
    const double cpts[9] = { 0.5, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0 };
    ASSERT_EQ(gdft_bas_scr(cplan, cpts, 3), 1);
    ASSERT_EQ(gdft_bas_maxatm(cplan), 1);
    double cout[4 * 1 * 3] = { 0 };
    ASSERT_EQ(gdft_bas_eval(cplan, cpts, 3, 3, 1, cout), 0);
    for (int p = 0; p < 3; p++) {
        const double dx = cpts[3 * p + 0], dy = cpts[3 * p + 1], dz = cpts[3 * p + 2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const double e1 = exp(-r2), e2 = exp(-0.5 * r2);
        const double val = 0.6 * e1 + 0.4 * e2;
        const double gs = 0.6 * -2.0 * e1 + 0.4 * -1.0 * e2;
        ASSERT_NEAR(cout[(0 * 1 + 0) * 3 + p], val, 1e-5);
        ASSERT_NEAR(cout[(1 * 1 + 0) * 3 + p], gs * dx, 1e-5);
        ASSERT_NEAR(cout[(2 * 1 + 0) * 3 + p], gs * dy, 1e-5);
        ASSERT_NEAR(cout[(3 * 1 + 0) * 3 + p], gs * dz, 1e-5);
    }

    /* Screening edge: a far block screens every shell out, and empty input screens nothing in. */
    const double fpts[6] = { 50.0, 0.0, 0.0, 51.0, 0.0, 0.0 };
    ASSERT_EQ(gdft_bas_scr(cplan, fpts, 2), 0);
    ASSERT_EQ(gdft_bas_maxatm(cplan), 0);
    ASSERT_EQ(gdft_bas_scr(cplan, NULL, 0), 0);

    /* Underflow edge: an unscreened shell with alpha*r^2 past the exp floor evaluates to exact zero, never NaN. */
    bas_rec_t urec = crec;
    urec.exp_cut = 1e30;
    void *uplan = gdft_bas_new(&urec, 1, 0);
    ASSERT_TRUE(uplan != NULL);
    ASSERT_EQ(gdft_bas_scr(uplan, fpts, 2), 1);
    double uout[4 * 1 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_eval(uplan, fpts, 2, 2, 1, uout), 0);
    for (int i = 0; i < 8; i++)
        ASSERT_TRUE(uout[i] == 0.0);

    /* Tight-primitive clamp edge: (-2*alpha)^q overflows float, clamps to +-1e30, and still
     * annihilates against the underflowed exponential: finite zeros in every derivative row. */
    const double texpn[2] = { 1e30, 1e30 };
    const double tmin_exp[1] = { 1e30 };
    bas_rec_t trec = urec;
    trec.expn = texpn;
    trec.min_exp = tmin_exp;
    void *tplan = gdft_bas_new(&trec, 1, 0);
    ASSERT_TRUE(tplan != NULL);
    const double tpts[6] = { 0.0, 0.0, 0.0, 0.5, 0.0, 0.0 };
    ASSERT_EQ(gdft_bas_scr(tplan, tpts, 2), 1);
    double tout[4 * 1 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_eval(tplan, tpts, 2, 2, 1, tout), 0);
    ASSERT_NEAR(tout[(0 * 1 + 0) * 2 + 0], 1.0, 1e-6);
    ASSERT_NEAR(tout[(0 * 1 + 0) * 2 + 1], 0.0, 1e-6);
    for (int comp = 1; comp < 4; comp++)
        for (int p = 0; p < 2; p++)
            ASSERT_TRUE(tout[(comp * 1 + 0) * 2 + p] == 0.0);

    /* Invalid plan orders are rejected without touching the record. */
    ASSERT_TRUE(gdft_bas_new(&rec, 8, 0) == NULL);
    ASSERT_TRUE(gdft_bas_new(&rec, -1, 0) == NULL);

    /* cc-pVDZ-style H pair on one atom: a 3-primitive contracted s with the actual
     * cc-pVDZ H exponents/coefficients plus the 0.122 diffuse s. Values and gradients
     * match the primitive sums exactly; both functions share one atom (maxatm 2). */
    {
        /* ctrs is (nshell,3): 2 shells need 6 floats (basis.c:257 ctrs[3*s+a] reads shell 1 at [3..5]). */
        const double hctrs[6] = { 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 };
        const int64_t hatoms[2] = { 0, 0 };
        const int64_t hlmom[2] = { 0, 0 };
        const int64_t hprim0[2] = { 0, 3 };
        const int64_t hnprim[2] = { 3, 1 };
        const int64_t hc0[2] = { 0, 3 };
        const int64_t hnctr[2] = { 1, 1 };
        const double hexpn[4] = { 13.01, 1.962, 0.4446, 0.122 };
        const double hcoeffs[4] = { 0.019685, 0.137977, 0.478148, 1.0 };
        const double hmin_exp[2] = { 0.4446, 0.122 };
        const int64_t hfn0[2] = { 0, 1 };
        const int64_t hnfn[2] = { 1, 1 };
        bas_rec_t hrec = { hctrs, hatoms, hlmom, hprim0, hnprim, hc0, hnctr, hexpn, hcoeffs,
            hmin_exp, hfn0, hnfn, nmono, mpow, row_offs, term0, term_c, term_mono, term_nr,
            2, 2, 4, 30.0 };
        void *hplan = gdft_bas_new(&hrec, 1, 0);
        ASSERT_TRUE(hplan != NULL);
        const double hpts[9] = { 0.5, 0.1, -0.2, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0 };
        ASSERT_EQ(gdft_bas_scr(hplan, hpts, 3), 2);
        ASSERT_EQ(gdft_bas_maxatm(hplan), 2);
        /* out is (ncomp,nact,npt)=(4,2,3): 24 floats (basis.c:164 phi+comp*cs+f*fs, cs=nact*npt). */
        double hout[24] = { 0 };
        ASSERT_EQ(gdft_bas_eval(hplan, hpts, 3, 3, 1, hout), 0);
        for (int hp = 0; hp < 3; hp++) {
            const double hdx = hpts[3 * hp], hdy = hpts[3 * hp + 1], hdz = hpts[3 * hp + 2];
            const double hr2 = hdx * hdx + hdy * hdy + hdz * hdz;
            const double he1 = exp(-13.01 * hr2), he2 = exp(-1.962 * hr2), he3 = exp(-0.4446 * hr2);
            const double hval0 = 0.019685 * he1 + 0.137977 * he2 + 0.478148 * he3;
            const double hgs0 = 0.019685 * -26.02 * he1 + 0.137977 * -3.924 * he2
                + 0.478148 * -0.8892 * he3;
            const double he4 = exp(-0.122 * hr2);
            ASSERT_NEAR(hout[(0 * 2 + 0) * 3 + hp], hval0, 1e-5);
            ASSERT_NEAR(hout[(1 * 2 + 0) * 3 + hp], hgs0 * hdx, 1e-5);
            ASSERT_NEAR(hout[(2 * 2 + 0) * 3 + hp], hgs0 * hdy, 1e-5);
            ASSERT_NEAR(hout[(3 * 2 + 0) * 3 + hp], hgs0 * hdz, 1e-5);
            ASSERT_NEAR(hout[(0 * 2 + 1) * 3 + hp], he4, 1e-5);
            ASSERT_NEAR(hout[(1 * 2 + 1) * 3 + hp], -0.244 * he4 * hdx, 1e-5);
            ASSERT_NEAR(hout[(2 * 2 + 1) * 3 + hp], -0.244 * he4 * hdy, 1e-5);
            ASSERT_NEAR(hout[(3 * 2 + 1) * 3 + hp], -0.244 * he4 * hdz, 1e-5);
        }
        gdft_bas_free(hplan);
    }

    /* Uncontracted-shell corner: nctr == nprim with one-hot coefficients exercises the
     * coeffs[c0 + c*nprim + i] stride; each function equals its lone primitive. */
    {
        const double uctrs[3] = { 0.0, 0.0, 0.0 };
        const int64_t uatoms[1] = { 0 };
        const int64_t ulmom[1] = { 0 };
        const int64_t uprim0[1] = { 0 };
        const int64_t unprim[1] = { 2 };
        const int64_t uc0[1] = { 0 };
        const int64_t unctr[1] = { 2 };
        const double uexpn[2] = { 1.0, 0.5 };
        const double ucoeffs[4] = { 1.0, 0.0, 0.0, 1.0 };
        const double umin_exp[1] = { 0.5 };
        const int64_t ufn0[1] = { 0 };
        const int64_t unfn[1] = { 2 };
        bas_rec_t urec2 = { uctrs, uatoms, ulmom, uprim0, unprim, uc0, unctr, uexpn, ucoeffs,
            umin_exp, ufn0, unfn, nmono, mpow, row_offs, term0, term_c, term_mono, term_nr,
            1, 2, 4, 30.0 };
        void *uplan2 = gdft_bas_new(&urec2, 1, 0);
        ASSERT_TRUE(uplan2 != NULL);
        const double upts[6] = { 0.5, 0.0, 0.0, 0.0, 1.0, 0.0 };
        ASSERT_EQ(gdft_bas_scr(uplan2, upts, 2), 2);
        double uout2[16] = { 0 };
        ASSERT_EQ(gdft_bas_eval(uplan2, upts, 2, 2, 1, uout2), 0);
        for (int up = 0; up < 2; up++) {
            const double udx = upts[3 * up], udy = upts[3 * up + 1], udz = upts[3 * up + 2];
            const double ur2 = udx * udx + udy * udy + udz * udz;
            const double ue1 = exp(-ur2), ue2 = exp(-0.5 * ur2);
            ASSERT_NEAR(uout2[(0 * 2 + 0) * 2 + up], ue1, 1e-6);
            ASSERT_NEAR(uout2[(0 * 2 + 1) * 2 + up], ue2, 1e-6);
            ASSERT_NEAR(uout2[(1 * 2 + 0) * 2 + up], -2.0 * udx * ue1, 1e-6);
            ASSERT_NEAR(uout2[(1 * 2 + 1) * 2 + up], -1.0 * udx * ue2, 1e-6);
            ASSERT_NEAR(uout2[(2 * 2 + 0) * 2 + up], -2.0 * udy * ue1, 1e-6);
            ASSERT_NEAR(uout2[(2 * 2 + 1) * 2 + up], -1.0 * udy * ue2, 1e-6);
            ASSERT_NEAR(uout2[(3 * 2 + 0) * 2 + up], -2.0 * udz * ue1, 1e-6);
            ASSERT_NEAR(uout2[(3 * 2 + 1) * 2 + up], -1.0 * udz * ue2, 1e-6);
        }
        gdft_bas_free(uplan2);
    }

    /* 3-atom screening: atoms at 0/20/40 bohr with points hugging atom 0 leave exactly
     * one function live (maxatm 1); a far block screens everything out. */
    {
        const double wctrs[9] = { 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 40.0, 0.0, 0.0 };
        const int64_t watoms[3] = { 0, 1, 2 };
        const int64_t wlmom[3] = { 0, 0, 0 };
        const int64_t wprim0[3] = { 0, 1, 2 };
        const int64_t wnprim[3] = { 1, 1, 1 };
        const int64_t wc0[3] = { 0, 1, 2 };
        const int64_t wnctr[3] = { 1, 1, 1 };
        const double wexpn[3] = { 1.0, 1.0, 1.0 };
        const double wcoeffs[3] = { 1.0, 1.0, 1.0 };
        const double wmin_exp[3] = { 1.0, 1.0, 1.0 };
        const int64_t wfn0[3] = { 0, 1, 2 };
        const int64_t wnfn[3] = { 1, 1, 1 };
        bas_rec_t wrec = { wctrs, watoms, wlmom, wprim0, wnprim, wc0, wnctr, wexpn, wcoeffs,
            wmin_exp, wfn0, wnfn, nmono, mpow, row_offs, term0, term_c, term_mono, term_nr,
            3, 3, 4, 30.0 };
        void *wplan = gdft_bas_new(&wrec, 1, 0);
        ASSERT_TRUE(wplan != NULL);
        const double wpts[6] = { 0.1, 0.0, 0.0, -0.1, 0.0, 0.0 };
        ASSERT_EQ(gdft_bas_scr(wplan, wpts, 2), 1);
        ASSERT_EQ(gdft_bas_sh(wplan)[0], 0);
        ASSERT_EQ(gdft_bas_fn(wplan)[0], 0);
        ASSERT_EQ(gdft_bas_maxatm(wplan), 1);
        const double wfar[6] = { 200.0, 0.0, 0.0, 201.0, 0.0, 0.0 };
        ASSERT_EQ(gdft_bas_scr(wplan, wfar, 2), 0);
        ASSERT_EQ(gdft_bas_maxatm(wplan), 0);
        gdft_bas_free(wplan);
    }

    /* Diffuse-tail eval edge: alpha=0.05 still resolves exactly at 3-4 bohr (no underflow),
     * pinning the value and gradient a population analysis would condense. */
    {
        const double gctrs[3] = { 0.0, 0.0, 0.0 };
        const int64_t gatoms[1] = { 0 };
        const int64_t glmom[1] = { 0 };
        const int64_t gprim0[1] = { 0 };
        const int64_t gnprim[1] = { 1 };
        const int64_t gc0[1] = { 0 };
        const int64_t gnctr[1] = { 1 };
        const double gexpn[1] = { 0.05 };
        const double gcoeffs[1] = { 1.0 };
        const double gmin_exp[1] = { 0.05 };
        const int64_t gfn0[1] = { 0 };
        const int64_t gnfn[1] = { 1 };
        bas_rec_t grec = { gctrs, gatoms, glmom, gprim0, gnprim, gc0, gnctr, gexpn, gcoeffs,
            gmin_exp, gfn0, gnfn, nmono, mpow, row_offs, term0, term_c, term_mono, term_nr,
            1, 1, 4, 30.0 };
        void *gplan = gdft_bas_new(&grec, 1, 0);
        ASSERT_TRUE(gplan != NULL);
        const double gpts[6] = { 3.0, 0.0, 0.0, 0.0, 4.0, 0.0 };
        ASSERT_EQ(gdft_bas_scr(gplan, gpts, 2), 1);
        double gout[8] = { 0 };
        ASSERT_EQ(gdft_bas_eval(gplan, gpts, 2, 2, 1, gout), 0);
        const double gv0 = exp(-0.45), gv1 = exp(-0.8);
        ASSERT_TRUE(gv0 > 0.5 && gv1 > 0.4);
        ASSERT_NEAR(gout[(0 * 1 + 0) * 2 + 0], gv0, 1e-6);
        ASSERT_NEAR(gout[(0 * 1 + 0) * 2 + 1], gv1, 1e-6);
        ASSERT_NEAR(gout[(1 * 1 + 0) * 2 + 0], -0.3 * gv0, 1e-6);
        ASSERT_NEAR(gout[(1 * 1 + 0) * 2 + 1], 0.0, 1e-6);
        ASSERT_NEAR(gout[(2 * 1 + 0) * 2 + 0], 0.0, 1e-6);
        ASSERT_NEAR(gout[(2 * 1 + 0) * 2 + 1], -0.4 * gv1, 1e-6);
        gdft_bas_free(gplan);
    }

    /* Staged route fields: 0/unset selects engine defaults (wiring pin: rename/removal fails to compile). */
    gdft_job sj;
    memset(&sj, 0, sizeof(sj));
    ASSERT_TRUE(sj.oniom_scale == 0.0);
    ASSERT_TRUE(sj.pbc_ncell_dft == 0 && sj.pbc_ncell_max == 0 && sj.pbc_ncell_min == 0);
    ASSERT_TRUE(sj.pbc_cell_range == 0.0);
    ASSERT_TRUE(sj.pbc_nk == 0);
    ASSERT_TRUE(sj.polar_step == 0.0);

    gdft_bas_free(cplan);
    gdft_bas_free(uplan);
    gdft_bas_free(tplan);
    gdft_bas_free(plan);
    return _gdft_nfail ? 1 : 0;
}
