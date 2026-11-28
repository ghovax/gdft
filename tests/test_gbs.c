/* The shipped basis files against the tables the molecular benchmark compiles in, and malformed input. */
#include "aux_data.h"
#include "gdft.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { MAXTEXT = 1 << 20 };

static char *file_text(const char *name) {
    char path[1024];
    snprintf(path, sizeof(path), "%s/%s", GDFT_BASIS_DIR, name);
    FILE *fp = fopen(path, "rb");
    char *text = fp ? calloc(MAXTEXT, 1) : NULL;
    if (text && fread(text, 1, MAXTEXT - 1, fp) == 0) free(text), text = NULL;
    if (fp) fclose(fp);
    return text;
}

static int near_value(double a, double b) { return fabs(a - b) <= 1e-7 * fabs(b); }

/* every shell of want occurs among the shells read */
static int holds_shells(const gdft_gbs_block *blk, const gdft_elem *want) {
    if (blk->nshell != want->nshell) return 0;
    for (int w = 0; w < want->nshell; w++) {
        const gdft_sh *ref = &want->shs[w];
        int found = 0;
        for (int s = 0; s < blk->nshell && !found; s++) {
            const gdft_sh *sh = &blk->shs[s];
            found = sh->l == ref->l && sh->nprim == ref->nprim;
            for (int k = 0; found && k < sh->nprim; k++)
                found = near_value(sh->expn[k], ref->expn[k]) && near_value(sh->coeffs[k], ref->coeffs[k]);
        }
        if (!found) return 0;
    }
    return 1;
}

static void files_match_tables(const char *file, const char *name, const gdft_elem *elems, int nelem) {
    char *text = file_text(file), err[256] = "";
    ASSERT_TRUE(text != NULL);
    const char *cur = text;
    gdft_gbs_block blk;
    int got, matched = 0;
    while ((got = gdft_gbs_next(&cur, &blk, err, sizeof(err))) == 1) {
        for (int e = 0; e < nelem; e++)
            if (!strcmp(elems[e].basis, name) && elems[e].z == blk.ctr[0]) matched += holds_shells(&blk, &elems[e]);
        gdft_gbs_free(&blk);
    }
    if (got < 0) fprintf(stderr, "%s: %s\n", file, err);
    ASSERT_EQ(got, 0);
    ASSERT_EQ(matched, 4);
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
}

/* Verify malformed basis blocks return parse error. */
static void t_gbs_bad(void) {
    static const char *const BAD[] = {"O\nS 1\n 1.0 1.0\n****\n", "Qq 0\nS 1\n 1.0 1.0\n****\n",
                                      "O 0\nS 2\n 1.0 1.0\n****\n", "O 0\nS 1\n -1.0 1.0\n****\n",
                                      "O 0\n****\n", "O 0\nS 1\n 1.0 0.0\n****\n"};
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
    ASSERT_NEAR(blk.ecp.expn[1], 2.5f, 1e-6);
    ASSERT_NEAR(blk.ecp.coeff[0], -28.0f, 1e-6);
    gdft_gbs_efree(&blk);
    ASSERT_EQ(gdft_gbs_enext(&cur, &blk, err, sizeof(err)), 0);
    ASSERT_TRUE(!strcmp(cur, "rest"));
    static const char *const BAD[] = {"Br 0\nX 1\n", "Br 0\nX 1 28\nl\n2\n1 5.0 1.0\n", "Br 0\nSDD\n",
                                      "Br 0\nX 0 28\nl\n1\n1 -5.0 1.0\n"};
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        cur = BAD[i];
        ASSERT_EQ(gdft_gbs_enext(&cur, &blk, err, sizeof(err)), -1);
    }
}

int main(void) {
    const int nbench = (int)(sizeof(BENCH_BASES) / sizeof(BENCH_BASES[0]));
    files_match_tables("sto-3g.gbs", "sto3g", BENCH_BASES, nbench);
    files_match_tables("def2svp.gbs", "def2svp", BENCH_BASES, nbench);
    files_match_tables("6-31gss.gbs", "631gss", BENCH_BASES, nbench);
    files_match_tables("def2-universal-jkfit.gbs", AUX_BASES[0].basis, AUX_BASES,
                       (int)(sizeof(AUX_BASES) / sizeof(AUX_BASES[0])));
    t_gbs_ok();
    t_gbs_bad();
    t_gbs_ecp();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
