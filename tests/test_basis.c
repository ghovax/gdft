#include "gdft.h"
#include "test.h"
#include <math.h>
#include <string.h>

typedef struct {
    const float *ctrs;
    const int64_t *atoms, *lmom;
    const int64_t *prim0, *nprim, *c0, *nctr;
    const float *expn, *coeffs, *min_exp;
    const int64_t *fn0, *nfn;
    const int64_t *nmono, *mpow, *row_offs, *term0;
    const float *term_c;
    const int64_t *term_mono, *term_nr;
    int64_t nshell, nao, nmono_tot;
    float exp_cut;
} bas_rec_t;

int main(void) {
    /* 2 s-shells on 2 atoms: atom 0 at (0,0,0) alpha=1.0, atom 1 at (2,0,0) alpha=0.5 */
    const float ctrs[6] = { 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f };
    const int64_t atoms[2] = { 0, 1 };
    const int64_t lmom[2] = { 0, 0 };
    const int64_t prim0[2] = { 0, 1 };
    const int64_t nprim[2] = { 1, 1 };
    const int64_t c0[2] = { 0, 1 };
    const int64_t nctr[2] = { 1, 1 };
    const float expn[2] = { 1.0f, 0.5f };
    const float coeffs[2] = { 1.0f, 1.0f };
    const float min_exp[2] = { 1.0f, 0.5f };
    const int64_t fn0[2] = { 0, 1 };
    const int64_t nfn[2] = { 1, 1 };
    /* Monomial table for l=0..1: nmono[0]=1, nmono[1]=4 (1, x, y, z) */
    const int64_t nmono[2] = { 4, 4 };
    const int64_t mpow[12] = { 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1 };
    const int64_t row_offs[2] = { 0, 1 };
    const int64_t term0[5] = { 0, 1, 2, 3, 4 };
    const float term_c[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    const int64_t term_mono[4] = { 0, 1, 2, 3 };
    const int64_t term_nr[4] = { 0, 1, 1, 1 };

    bas_rec_t rec = {
        ctrs, atoms, lmom, prim0, nprim, c0, nctr,
        expn, coeffs, min_exp, fn0, nfn, nmono, mpow,
        row_offs, term0, term_c, term_mono, term_nr,
        2, 2, 4, 30.0f
    };

    void *plan = gdft_bas_new(&rec, 1, 0);
    ASSERT_TRUE(plan != NULL);

    /* 3 points */
    const float pts[9] = { 0.0f, 0.0f, 0.0f, 1.0f, 0.5f, -0.5f, 2.0f, 0.0f, 0.0f };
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
    float out[4 * 2 * 3] = { 0 };
    ASSERT_EQ(gdft_bas_eval(plan, pts, 3, 3, 1, out), 0);

    for (int p = 0; p < 3; p++) {
        for (int s = 0; s < 2; s++) {
            float dx = pts[3 * p + 0] - ctrs[3 * s + 0];
            float dy = pts[3 * p + 1] - ctrs[3 * s + 1];
            float dz = pts[3 * p + 2] - ctrs[3 * s + 2];
            float r2 = dx * dx + dy * dy + dz * dz;
            float val = expf(-expn[s] * r2);
            float dvx = -2.0f * expn[s] * dx * val;
            float dvy = -2.0f * expn[s] * dy * val;
            float dvz = -2.0f * expn[s] * dz * val;
            ASSERT_NEAR(out[(0 * 2 + s) * 3 + p], val, 1e-6);
            ASSERT_NEAR(out[(1 * 2 + s) * 3 + p], dvx, 1e-6);
            ASSERT_NEAR(out[(2 * 2 + s) * 3 + p], dvy, 1e-6);
            ASSERT_NEAR(out[(3 * 2 + s) * 3 + p], dvz, 1e-6);
        }
    }

    /* Projection check */
    const int64_t splits[4 * 2] = { 0, -1, 0, -1, 1, -1, 2, -1 };
    const float grad[2 * 3] = { 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f };
    float proj[3 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_proj(plan, pts, 3, 3, splits, 1, grad, NULL, NULL, NULL, 0, 1, proj), 0);
    for (int s = 0; s < 2; s++) {
        float exp_x = 0.0f;
        for (int p = 0; p < 3; p++)
            exp_x += out[(0 * 2 + s) * 3 + p] + out[(1 * 2 + s) * 3 + p];
        ASSERT_NEAR(proj[0 * 2 + s], exp_x, 1e-5);
    }
    for (int p = 0; p < 3; p++) {
        for (int s = 0; s < 2; s++) {
            float dx = pts[3 * p + 0] - ctrs[3 * s + 0];
            float dy = pts[3 * p + 1] - ctrs[3 * s + 1];
            float dz = pts[3 * p + 2] - ctrs[3 * s + 2];
            float val = expf(-expn[s] * (dx * dx + dy * dy + dz * dz));
        }
    }

    /* Contracted s-shell (Gen-style): value and gradient match the primitive sum. */
    const float cctrs[3] = { 0.0f, 0.0f, 0.0f };
    const int64_t catoms[1] = { 0 };
    const int64_t clmom[1] = { 0 };
    const int64_t cprim0[1] = { 0 };
    const int64_t cnprim[1] = { 2 };
    const int64_t cc0[1] = { 0 };
    const int64_t cnctr[1] = { 1 };
    const float cexpn[2] = { 1.0f, 0.5f };
    const float ccoeffs[2] = { 0.6f, 0.4f };
    const float cmin_exp[1] = { 0.5f };
    const int64_t cfn0[1] = { 0 };
    const int64_t cnfn[1] = { 1 };
    bas_rec_t crec = {
        cctrs, catoms, clmom, cprim0, cnprim, cc0, cnctr,
        cexpn, ccoeffs, cmin_exp, cfn0, cnfn, nmono, mpow,
        row_offs, term0, term_c, term_mono, term_nr,
        1, 1, 4, 30.0f
    };
    void *cplan = gdft_bas_new(&crec, 1, 0);
    ASSERT_TRUE(cplan != NULL);
    const float cpts[9] = { 0.5f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 2.0f };
    ASSERT_EQ(gdft_bas_scr(cplan, cpts, 3), 1);
    ASSERT_EQ(gdft_bas_maxatm(cplan), 1);
    float cout[4 * 1 * 3] = { 0 };
    ASSERT_EQ(gdft_bas_eval(cplan, cpts, 3, 3, 1, cout), 0);
    for (int p = 0; p < 3; p++) {
        const float dx = cpts[3 * p + 0], dy = cpts[3 * p + 1], dz = cpts[3 * p + 2];
        const float r2 = dx * dx + dy * dy + dz * dz;
        const float e1 = expf(-r2), e2 = expf(-0.5f * r2);
        const float val = 0.6f * e1 + 0.4f * e2;
        const float gs = 0.6f * -2.0f * e1 + 0.4f * -1.0f * e2;
        ASSERT_NEAR(cout[(0 * 1 + 0) * 3 + p], val, 1e-5);
        ASSERT_NEAR(cout[(1 * 1 + 0) * 3 + p], gs * dx, 1e-5);
        ASSERT_NEAR(cout[(2 * 1 + 0) * 3 + p], gs * dy, 1e-5);
        ASSERT_NEAR(cout[(3 * 1 + 0) * 3 + p], gs * dz, 1e-5);
    }

    /* Screening edge: a far block screens every shell out, and empty input screens nothing in. */
    const float fpts[6] = { 50.0f, 0.0f, 0.0f, 51.0f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_bas_scr(cplan, fpts, 2), 0);
    ASSERT_EQ(gdft_bas_maxatm(cplan), 0);
    ASSERT_EQ(gdft_bas_scr(cplan, NULL, 0), 0);

    /* Underflow edge: an unscreened shell with alpha*r^2 past the exp floor evaluates to exact zero, never NaN. */
    bas_rec_t urec = crec;
    urec.exp_cut = 1e30f;
    void *uplan = gdft_bas_new(&urec, 1, 0);
    ASSERT_TRUE(uplan != NULL);
    ASSERT_EQ(gdft_bas_scr(uplan, fpts, 2), 1);
    float uout[4 * 1 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_eval(uplan, fpts, 2, 2, 1, uout), 0);
    for (int i = 0; i < 8; i++)
        ASSERT_TRUE(uout[i] == 0.0f);

    /* Tight-primitive clamp edge: (-2*alpha)^q overflows float, clamps to +-1e30, and still
     * annihilates against the underflowed exponential: finite zeros in every derivative row. */
    const float texpn[2] = { 1e30f, 1e30f };
    const float tmin_exp[1] = { 1e30f };
    bas_rec_t trec = urec;
    trec.expn = texpn;
    trec.min_exp = tmin_exp;
    void *tplan = gdft_bas_new(&trec, 1, 0);
    ASSERT_TRUE(tplan != NULL);
    const float tpts[6] = { 0.0f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f };
    ASSERT_EQ(gdft_bas_scr(tplan, tpts, 2), 1);
    float tout[4 * 1 * 2] = { 0 };
    ASSERT_EQ(gdft_bas_eval(tplan, tpts, 2, 2, 1, tout), 0);
    ASSERT_NEAR(tout[(0 * 1 + 0) * 2 + 0], 1.0f, 1e-6);
    ASSERT_NEAR(tout[(0 * 1 + 0) * 2 + 1], 0.0f, 1e-6);
    for (int comp = 1; comp < 4; comp++)
        for (int p = 0; p < 2; p++)
            ASSERT_TRUE(tout[(comp * 1 + 0) * 2 + p] == 0.0f);

    /* Invalid plan orders are rejected without touching the record. */
    ASSERT_TRUE(gdft_bas_new(&rec, 8, 0) == NULL);
    ASSERT_TRUE(gdft_bas_new(&rec, -1, 0) == NULL);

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
