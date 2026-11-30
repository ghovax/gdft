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

    gdft_bas_free(plan);
    return _gdft_nfail ? 1 : 0;
}
