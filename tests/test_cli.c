/* In-memory end-to-end tests of the g16 Gaussian front end (no temporary files or shell rm). */
#include "g16.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *run_mem(const char *gjf, int expect_rc) {
    char *buf = NULL;
    size_t len = 0;
    const int rc = g16_eval_mem(gjf, &buf, &len);
    ASSERT_EQ(rc, expect_rc);
    return buf;
}

static void t_cli_bnr(void) {
    char *s = run_mem("# hf sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n", 0);
    ASSERT_TRUE(s && strstr(s, "Entering Gaussian System, Link 0=g16") != NULL);
    ASSERT_TRUE(strstr(s, "SCF Done:  E(RHF) =") != NULL);
    ASSERT_TRUE(strstr(s, "Normal termination") != NULL);
    free(s);
}

static void t_cli_err(void) {
    char *s = run_mem("# hf sto-3g scf=(maxcycle=1) force\n\nwater\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n", -1);
    ASSERT_TRUE(s && strstr(s, "Error termination") != NULL);
    free(s);
}

static void t_cli_bad(void) {
    char *s = run_mem("# bad_keyword\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1);
    ASSERT_TRUE(s && strstr(s, "Error termination") != NULL);
    free(s);
}

static void t_bas_run(void) {
    static const char *const B[] = {"# HF/STO-3G", "# HF/STO-6G", "# HF/3-21G", "# HF/6-31G*", "# HF/6-311G**", "# HF/def2-SVP", "# HF/cc-pVDZ"};
    char inp[256];
    for (size_t i = 0; i < sizeof(B) / sizeof(B[0]); i++) {
        snprintf(inp, sizeof(inp), "%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", B[i]);
        char *s = run_mem(inp, 0);
        ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
        free(s);
    }
}

static void t_guess_mix(void) {
    char *s = run_mem("# uhf/sto-3g guess=mix\n\nh2 stretched\n\n0 1\nH 0 0 0\nH 0 0 2.5\n\n", 0);
    ASSERT_TRUE(s && strstr(s, "<S**2>=") != NULL);
    double s2 = 0.0;
    ASSERT_EQ(sscanf(strstr(s, "<S**2>=") + 7, "%lf", &s2), 1);
    ASSERT_TRUE(s2 > 0.5);
    free(s);
}

static void t_xc_ref(void) {
    static const char *const F[] = {"PBEPBE", "BLYP", "BP86", "B3LYP", "PBE1PBE", "TPSS", "M062X", "SCAN"};
    char inp[256];
    for (size_t i = 0; i < sizeof(F) / sizeof(F[0]); i++) {
        snprintf(inp, sizeof(inp), "# %s/STO-3G\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", F[i]);
        char *s = run_mem(inp, 0);
        ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
        free(s);
    }
}

static void t_rohf_ref(void) {
    char *s = run_mem("# ROHF/STO-3G\n\nh2+\n\n1 2\nH 0 0 0\nH 0 0 1.0\n", 0);
    ASSERT_TRUE(s && strstr(s, "E(ROHF)") != NULL);
    free(s);
}

static void t_stab_opt(void) {
    char *s1 = run_mem("# rhf/sto-3g stable\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n", 0);
    ASSERT_TRUE(s1 && strstr(s1, "instability") != NULL);
    free(s1);
    char *s2 = run_mem("# rhf/sto-3g stable=opt\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n", 0);
    ASSERT_TRUE(s2 && strstr(s2, "Normal termination") != NULL);
    free(s2);
}

static void t_nddo_rel(void) {
    static const char *const M[] = {"# PM7 opt", "# PM6 opt", "# AM1 opt", "# MNDO opt"};
    char inp[256];
    for (size_t i = 0; i < sizeof(M) / sizeof(M[0]); i++) {
        snprintf(inp, sizeof(inp), "%s\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n", M[i]);
        char *s = run_mem(inp, 0);
        ASSERT_TRUE(s && strstr(s, "Optimization completed.") != NULL && strstr(s, "Normal termination") != NULL);
        free(s);
    }
    char *x = run_mem("# HF/STO-3G Integral=X2C\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(x && strstr(x, "Normal termination") != NULL);
    free(x);
}

static void t_disp_rsh_posthf(void) {
    static const char *const R[] = {
        "# B3LYP/STO-3G EmpiricalDispersion=GD3BJ", "# CAM-B3LYP/STO-3G", "# wB97XD/STO-3G",
        "# B2PLYP/STO-3G", "# MP2/STO-3G", "# CCSD/STO-3G", "# CCSD(T)/STO-3G",
        "# CASSCF(2,2)/STO-3G", "# MRCI/STO-3G"
    };
    char inp[256];
    for (size_t i = 0; i < sizeof(R) / sizeof(R[0]); i++) {
        snprintf(inp, sizeof(inp), "%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", R[i]);
        char *s = run_mem(inp, 0);
        ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
        free(s);
    }
}

static void t_props_chg_oniom(void) {
    char *s = run_mem("# HF/STO-3G NMR=GIAO Pop=NBO\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
    free(s);
    char *c = run_mem("#P HF/STO-3G Force Charge\n\nchg\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n\n2.0 0.0 0.0 0.5\n-2.0 1.0 0.0 -0.5\n", 0);
    ASSERT_TRUE(c && strstr(c, "E(RHF) =") != NULL);
    double e = 0.0;
    ASSERT_EQ(sscanf(strstr(c, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9674778141)) < 1e-4);
    free(c);
    char *o = run_mem("#P ONIOM(HF/STO-3G:PM7) Force\n\noniom2\n\n0 1\nC 0 0 0 H\nH 0 1.01 -0.38 H\nH 0.875 -0.505 -0.38 H\nH -0.875 -0.505 -0.38 H\nC 0 0 1.53 L H 1\nH 0 -1.01 1.91 L\nH -0.875 0.505 1.91 L\nH 0.875 0.505 1.91 L\n", 0);
    ASSERT_TRUE(o && strstr(o, "ONIOM: extrapolated energy") != NULL);
    free(o);
}

static void t_md_pbc_fld(void) {
    char *m = run_mem("# HF/STO-3G BOMD(MaxPoints=2,StepSize=0.2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(m && strstr(m, "TRJ-Step    2") != NULL);
    free(m);
    char *p = run_mem("# HF/STO-3G PBC\n\nh2_chain\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 3.0 0 0\n", 0);
    ASSERT_TRUE(p && strstr(p, "PBC: unit-cell energy") != NULL);
    free(p);
    char *f = run_mem("#P HF/STO-3G NoSymm Field=Z+50\n\nfld\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(f && strstr(f, "E(RHF) =") != NULL);
    double e = 0.0;
    ASSERT_EQ(sscanf(strstr(f, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9663678341)) < 1e-4);
    free(f);
    char *q = run_mem("#P PBEPBE/STO-3G SCF=(QC,Fermi=0.005) Integral=Grid=UltraFine\n\nqc\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(q && strstr(q, "Normal termination") != NULL);
    free(q);
}

static void t_p4_grp2(void) {
    char *a = run_mem("# HF/STO-3G Freq=ReadIsotopes\n\nD2\n\n0 1\nH 0 0 0\nH 0 0 0.712\n\n298.15 1.0\n2.014102\n2.014102\n", 0);
    ASSERT_TRUE(a && strstr(a, "mass   2.01410") != NULL);
    free(a);
    char *b = run_mem("# HF/STO-3G Counterpoise=2\n\nHe2\n\n0 1 0 1 0 1\nHe(Fragment=1) 0 0 0\nHe(Fragment=2) 0 0 2.5\n", 0);
    ASSERT_TRUE(b && strstr(b, "Counterpoise corrected energy") != NULL && strstr(b, "BSSE energy") != NULL);
    free(b);
}

static void t_p4_grp3(void) {
    static const char *const R[] = {"# MP3/STO-3G", "# MP4/STO-3G", "# CISD/STO-3G", "# QCISD(T)/STO-3G",
                                    "# EOMCCSD/STO-3G", "# G3", "# CBS-QB3", "# PM3", "# ZINDO", "# DFTB"};
    char inp[256];
    for (size_t i = 0; i < sizeof(R) / sizeof(R[0]); i++) {
        snprintf(inp, sizeof(inp), "%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", R[i]);
        char *s = run_mem(inp, 0);
        ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
        free(s);
    }
}

static void t_p4_grp4(void) {
    char *a = run_mem("# HF/STO-3G SCRF=(COSMORS,Solvent=water) Pop=ChelpG Output=MOLDEN Cube=Density\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(a && strstr(a, "Extended atomic charges (ChelpG)") != NULL);
    ASSERT_TRUE(strstr(a, "MOLDEN") != NULL && strstr(a, "Volumetric Cube") != NULL);
    free(a);
    char *b = run_mem("# HF/STO-3G SCRF=(Onsager,Solvent=water) Pop=CM5\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(b && strstr(b, "Extended atomic charges (CM5)") != NULL);
    free(b);
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    t_cli_bnr();
    t_cli_err();
    t_cli_bad();
    t_bas_run();
    t_guess_mix();
    t_xc_ref();
    t_rohf_ref();
    t_stab_opt();
    t_nddo_rel();
    t_disp_rsh_posthf();
    t_props_chg_oniom();
    t_md_pbc_fld();
    t_p4_grp2();
    t_p4_grp3();
    t_p4_grp4();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
