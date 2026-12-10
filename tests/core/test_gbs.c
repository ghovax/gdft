/* Gaussian basis-set (.gbs) and ECP parser tests against real basis/ files. */
#include "gdft.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *file_text(const char *name) {
    char path[512];
    snprintf(path, sizeof(path), "%s/%s", GDFT_BASIS_DIR, name);
    FILE *fp = fopen(path, "rb");
    if (!fp)
        return NULL;
    fseek(fp, 0, SEEK_END);
    const long len = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = len > 0 ? malloc((size_t)len + 1) : NULL;
    if (!buf || (long)fread(buf, 1, (size_t)len, fp) != len)
        free(buf), buf = NULL;
    else
        buf[len] = '\0';
    fclose(fp);
    return buf;
}

static void check_gbs_file(const char *file, int min_elems) {
    char *text = file_text(file), err[256] = "";
    ASSERT_TRUE(text != NULL);
    if (!text)
        return;
    const char *cur = text;
    gdft_gbs_block blk;
    int got, nelem = 0, seen_hcno = 0;
    while ((got = gdft_gbs_next(&cur, &blk, err, sizeof(err))) == 1) {
        ASSERT_TRUE(blk.nctr > 0 && blk.nshell > 0);
        for (int c = 0; c < blk.nctr; c++) {
            const int z = blk.ctr[c];
            nelem++;
            if (z == 1)
                seen_hcno |= 1;
            if (z == 6)
                seen_hcno |= 2;
            if (z == 7)
                seen_hcno |= 4;
            if (z == 8)
                seen_hcno |= 8;
        }
        for (int s = 0; s < blk.nshell; s++) {
            const gdft_sh *sh = &blk.shs[s];
            ASSERT_TRUE(sh->l >= 0 && sh->l <= 6 && sh->nprim > 0 && sh->nctr > 0);
            if (s > 0)
                ASSERT_TRUE(blk.shs[s - 1].l <= sh->l);
            for (int k = 0; k < sh->nprim; k++) {
                ASSERT_TRUE(isfinite(sh->expn[k]) && sh->expn[k] > 0.0);
                ASSERT_TRUE(isfinite(sh->coeffs[k]));
            }
        }
        gdft_gbs_free(&blk);
    }
    if (got < 0)
        fprintf(stderr, "%s: %s\n", file, err);
    ASSERT_EQ(got, 0);
    ASSERT_TRUE(nelem >= min_elems);
    ASSERT_EQ(seen_hcno, 15);
    free(text);
}

/* Verify valid Gaussian basis blocks parse cleanly. */
static void t_gbs_ok(void) {
    char err[256] = "";
    const char *cur = "C H 3 0\n6-31G(d)\n****\n! own shells\nO 0\nSP 1 1.00\n 0.5D+00 1.0 1.0\n****\n\nrest";
    gdft_gbs_block blk;
    ASSERT_EQ(gdft_gbs_next(&cur, &blk, err, sizeof(err)), 1);
    ASSERT_TRUE(blk.nctr == 3 && blk.ctr[0] == 6 && blk.ctr[1] == 1 && blk.ctr[2] == -3);
    ASSERT_TRUE(!strcmp(blk.set, "6-31G(d)") && !blk.nshell);
    ASSERT_EQ(gdft_gbs_next(&cur, &blk, err, sizeof(err)), 1);
    ASSERT_TRUE(blk.nshell == 2 && blk.shs[0].l == 0 && blk.shs[1].l == 1);
    ASSERT_NEAR(blk.shs[0].coeffs[0], gdft_prim_norm(0, 0.5), 1e-12);
    gdft_gbs_free(&blk);
    ASSERT_EQ(gdft_gbs_next(&cur, &blk, err, sizeof(err)), 0);
    ASSERT_TRUE(!strcmp(cur, "rest"));
    /* Multiple SP shells must be stably sorted by angular momentum l: S, S, S, P, P, D. */
    cur = "C 0\nS 1 1.0\n 100.0 1.0\nSP 1 1.0\n 5.0 1.0 1.0\nSP 1 1.0\n 0.2 1.0 1.0\nD 1 1.0\n 0.8 1.0\n****\n";
    ASSERT_EQ(gdft_gbs_next(&cur, &blk, err, sizeof(err)), 1);
    ASSERT_EQ(blk.nshell, 6);
    ASSERT_TRUE(blk.shs[0].l == 0 && blk.shs[1].l == 0 && blk.shs[2].l == 0);
    ASSERT_TRUE(blk.shs[3].l == 1 && blk.shs[4].l == 1 && blk.shs[5].l == 2);
    ASSERT_NEAR(blk.shs[0].expn[0], 100.0, 1e-12);
    ASSERT_NEAR(blk.shs[1].expn[0], 5.0, 1e-12);
    ASSERT_NEAR(blk.shs[2].expn[0], 0.2, 1e-12);
    ASSERT_NEAR(blk.shs[3].expn[0], 5.0, 1e-12);
    ASSERT_NEAR(blk.shs[4].expn[0], 0.2, 1e-12);
    ASSERT_NEAR(blk.shs[5].expn[0], 0.8, 1e-12);
    gdft_gbs_free(&blk);
}

/* Verify malformed basis blocks return parse error. */
static void t_gbs_bad(void) {
    static const char *const BAD[] = { "O\nS 1\n 1.0 1.0\n****\n", "Qq 0\nS 1\n 1.0 1.0\n****\n",
        "O 0\nS 2\n 1.0 1.0\n****\n", "O 0\nS 1\n -1.0 1.0\n****\n",
        "O 0\n****\n", "O 0\nS 1\n 1.0 0.0\n****\n" };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        const char *cur = BAD[i];
        char err[256] = "";
        gdft_gbs_block blk;
        ASSERT_EQ(gdft_gbs_next(&cur, &blk, err, sizeof(err)), -1);
        ASSERT_TRUE(err[0] != '\0');
    }
}

/* Verify ECP blocks in GBS format parse cleanly. */
static void t_gbs_ecp(void) {
    const char *cur = "Br 0\nBR-ECP 1 28\nlocal\n 2\n1 5.0 -28.0\n2 2.5D+00 -3.0\ns-local\n1\n0 54.0 3.0\n\nrest";
    char err[256] = "";
    gdft_gbs_eblock blk;
    ASSERT_EQ(gdft_gbs_enext(&cur, &blk, err, sizeof(err)), 1);
    ASSERT_TRUE(blk.nctr == 1 && blk.ctr[0] == 35 && blk.ecp.ncore == 28 && blk.ecp.lmax == 1 && blk.ecp.nterm == 3);
    ASSERT_TRUE(blk.ecp.ang[0] == 1 && blk.ecp.ang[2] == 0 && blk.ecp.power[1] == 2 && blk.ecp.power[2] == 0);
    ASSERT_NEAR(blk.ecp.expn[1], 2.5, 1e-6);
    ASSERT_NEAR(blk.ecp.coeff[0], -28.0, 1e-6);
    gdft_gbs_efree(&blk);
    ASSERT_EQ(gdft_gbs_enext(&cur, &blk, err, sizeof(err)), 0);
    ASSERT_TRUE(!strcmp(cur, "rest"));
    static const char *const BAD[] = { "Br 0\nX 1\n", "Br 0\nX 1 28\nl\n2\n1 5.0 1.0\n", "Br 0\nSDD\n",
        "Br 0\nX 0 28\nl\n1\n1 -5.0 1.0\n" };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        cur = BAD[i];
        ASSERT_EQ(gdft_gbs_enext(&cur, &blk, err, sizeof(err)), -1);
    }
}

int main(void) {
    check_gbs_file("sto-3g.gbs", 4);
    check_gbs_file("3-21g.gbs", 4);
    check_gbs_file("6-31g.gbs", 4);
    check_gbs_file("6-31gss.gbs", 4);
    check_gbs_file("def2svp.gbs", 4);
    check_gbs_file("cc-pvdz.gbs", 4);
    check_gbs_file("def2-universal-jkfit.gbs", 4);
    t_gbs_ok();
    t_gbs_bad();
    t_gbs_ecp();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
