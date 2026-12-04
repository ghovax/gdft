/* In-memory checkpoint structure, primitive normalization, error handling, and /dev/null fchk tests. */
#include "gdft.h"
#include "test.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

enum { NATM = 2,
    NAO = 4,
    NMO = 3,
    NSHELL = 2,
    NPRIM = 3 };

static void *copy_buf(const void *src, size_t n) {
    void *p = malloc(n);
    if (p)
        memcpy(p, src, n);
    return p;
}

static gdft_ckpt sample_ckpt_make(void) {
    static const int32_t Z[NATM] = { 8, 1 };
    static const double XYZ[3 * NATM] = { 0.0, 0.0, 0.1, 0.0, 0.7, -0.4 };
    static const double GRAD[3 * NATM] = { 0.01, -0.02, 0.03, -0.01, 0.02, -0.03 };
    static const float MOA[NAO * NMO] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    static const float EPSA[NMO] = { -10.5f, -1.2f, 0.3f };
    static const float DENS[NAO * NAO] = {
        1.0f, 0.1f, 0.2f, 0.3f, 0.1f, 2.0f, 0.4f, 0.5f, 0.2f, 0.4f, 3.0f, 0.6f, 0.3f, 0.5f, 0.6f, 4.0f
    };
    static const int32_t SH_ATOM[NSHELL] = { 0, 1 }, SH_L[NSHELL] = { 0, 1 }, SH_NP[NSHELL] = { 2, 1 };
    static const double EXPN[NPRIM] = { 3.0, 0.5, 0.8 };
    static const double COEF[NPRIM] = { 0.6, 0.4, 1.0 };
    gdft_ckpt c = {
        .natm = NATM,
        .charge = 0,
        .mult = 1,
        .cartd = 0,
        .nao = NAO,
        .nmo = NMO,
        .energy = -1.5,
        .z = copy_buf(Z, sizeof(Z)),
        .xyz = copy_buf(XYZ, sizeof(XYZ)),
        .mo = copy_buf(MOA, sizeof(MOA)),
        .eps = copy_buf(EPSA, sizeof(EPSA)),
        .dens = copy_buf(DENS, sizeof(DENS)),
        .grad = copy_buf(GRAD, sizeof(GRAD)),
        .nshell = NSHELL,
        .nprim = NPRIM,
        .sh_atom = copy_buf(SH_ATOM, sizeof(SH_ATOM)),
        .sh_l = copy_buf(SH_L, sizeof(SH_L)),
        .sh_nprim = copy_buf(SH_NP, sizeof(SH_NP)),
        .expn = copy_buf(EXPN, sizeof(EXPN)),
        .coeffs = copy_buf(COEF, sizeof(COEF)),
    };
    snprintf(c.method, sizeof(c.method), "B3LYP");
    snprintf(c.basis, sizeof(c.basis), "def2svp");
    snprintf(c.title, sizeof(c.title), "sample");
    return c;
}

static void t_ckpt_fchk_devnull(void) {
    gdft_ckpt a = sample_ckpt_make();
    ASSERT_EQ(gdft_fchk_save(&a, "/dev/null"), GDFT_CK_OK);
    a.nshell = 1;
    ASSERT_EQ(gdft_fchk_save(&a, "/dev/null"), GDFT_CK_ECORRUPT);
    a.nshell = NSHELL;
    gdft_ckpt_free(&a);
    ASSERT_TRUE(a.z == NULL && a.mo == NULL && a.dens == NULL && a.grad == NULL);
}

static void t_ckpt_errors_and_norms(void) {
    gdft_ckpt a = sample_ckpt_make(), b = { 0 };
    ASSERT_EQ(gdft_ckpt_load(&b, "/nonexistent/gdft_missing.chk"), GDFT_CK_EOPEN);
    ASSERT_TRUE(gdft_ckpt_save(&a, "/dev/null/impossible.chk") != GDFT_CK_OK);
    for (int code = GDFT_CK_OK; code <= GDFT_CK_ENOMEM; code++) {
        const char *msg = gdft_ckpt_strerror(code);
        ASSERT_TRUE(msg != NULL && msg[0] != '\0');
    }
    for (int l = 0; l <= 3; l++) {
        const double n = gdft_prim_norm(l, 0.5);
        ASSERT_TRUE(isfinite(n) && n > 0.0);
    }
    gdft_ckpt_free(&a);
    gdft_ckpt_free(&b);
}

int main(void) {
    t_ckpt_fchk_devnull();
    t_ckpt_errors_and_norms();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
