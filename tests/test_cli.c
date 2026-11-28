/* In-memory end-to-end tests of the g16 Gaussian front end (no temporary files or shell rm). */
#include "g16.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MOL_XYZ_LARGE_ONLY
#include "../benchmarks/mol_xyz.h"

static char *run_mem(const char *gjf, int expect_rc) {
    char *buf = NULL;
    size_t len = 0;
    const int rc = g16_eval_mem(gjf, &buf, &len);
    if (rc != expect_rc) {
        fprintf(stderr, "FAIL rc=%d (want %d) for:\n%.120s\n", rc, expect_rc, gjf);
    }
    ASSERT_EQ(rc, expect_rc);
    return buf;
}

static void run_ok(const char *route, const char *geom) {
    char inp[2048];
    snprintf(inp, sizeof(inp), "%s\n\ntest\n\n%s\n", route, geom);
    char *s = run_mem(inp, 0);
    ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
    free(s);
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
    char *b = run_mem("# bad_keyword\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1);
    ASSERT_TRUE(b && strstr(b, "Error termination") != NULL);
    free(b);
}

static void t_bas_mat(void) {
    static const char *const B[] = {
        "STO-3G", "STO-6G", "3-21G", "6-31G", "6-31G*", "6-31G**",
        "6-31+G*", "6-311G**", "def2-SVP", "cc-pVDZ"
    };
    static const char *const G[] = {
        "0 1\nH 0 0 0\nH 0 0 0.74\n",
        "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n",
        "0 1\nC 0 0 0\nO 0 0 1.128\n"
    };
    char rt[128];
    for (size_t i = 0; i < sizeof(B) / sizeof(B[0]); i++)
        for (size_t j = 0; j < sizeof(G) / sizeof(G[0]); j++) {
            snprintf(rt, sizeof(rt), "# HF/%s", B[i]);
            run_ok(rt, G[j]);
        }
}

static void t_xc_mat(void) {
    static const char *const F[] = {
        "HF", "SVWN", "PBEPBE", "BLYP", "BP86", "B3LYP", "PBE1PBE",
        "TPSS", "M062X", "SCAN", "CAM-B3LYP", "wB97XD",
        "B3LYP EmpiricalDispersion=GD3", "PBEPBE EmpiricalDispersion=GD3BJ"
    };
    static const char *const G[] = {
        "0 1\nH 0 0 0\nH 0 0 0.74\n",
        "0 1\nLi 0 0 0\nH 0 0 1.595\n",
        "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n",
        "0 1\nN 0 0 0.11\nH 0 0.94 -0.26\nH 0.81 -0.47 -0.26\nH -0.81 -0.47 -0.26\n",
        "0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n",
        "0 1\nH 0 0 0\nF 0 0 0.917\n",
        "0 1\nN 0 0 0\nN 0 0 1.098\n",
        "0 1\nC 0 0 0\nO 0 0 1.205\nH 0 0.94 -0.58\nH 0 -0.94 -0.58\n"
    };
    char rt[128];
    for (size_t i = 0; i < sizeof(F) / sizeof(F[0]); i++)
        for (size_t j = 0; j < sizeof(G) / sizeof(G[0]); j++) {
            snprintf(rt, sizeof(rt), "# %s/STO-3G", F[i]);
            run_ok(rt, G[j]);
        }
}

static void t_row2_mol(void) {
    static const char *const G[] = {
        "0 1\nH 0 0 0\nCl 0 0 1.275\n",
        "0 1\nS 0 0 0.10\nH 0 0.96 -0.92\nH 0 -0.96 -0.92\n",
        "0 1\nP 0 0 0.12\nH 0 1.18 -0.76\nH 1.02 -0.59 -0.76\nH -1.02 -0.59 -0.76\n",
        "0 1\nSi 0 0 0\nH 0.85 0.85 0.85\nH -0.85 -0.85 0.85\nH -0.85 0.85 -0.85\nH 0.85 -0.85 -0.85\n",
        "0 1\nS 0 0 0.37\nO 0 1.24 -0.37\nO 0 -1.24 -0.37\n",
        "0 1\nB 0 0 0\nF 0 1.31 0\nF 1.13 -0.655 0\nF -1.13 -0.655 0\n",
        "0 1\nC 0 0 0\nH 0 0 1.06\nN 0 0 -1.15\n",
        "0 1\nC 0 0 0.67\nC 0 0 -0.67\nH 0 0.92 1.24\nH 0 -0.92 1.24\nH 0 0.92 -1.24\nH 0 -0.92 -1.24\n"
    };
    for (size_t j = 0; j < sizeof(G) / sizeof(G[0]); j++) {
        run_ok("# PBEPBE/STO-3G", G[j]);
        run_ok("# B3LYP/STO-3G Force", G[j]);
    }
}

static void t_spin_ions(void) {
    static const char *const CASES[] = {
        "1 2\nH 0 0 0\nH 0 0 1.0\n",
        "0 2\nC 0 0 0\nH 0 1.08 0\nH 0.935 -0.54 0\nH -0.935 -0.54 0\n",
        "0 3\nO 0 0 0\nO 0 0 1.208\n",
        "0 3\nC 0 0 0\nH 0 0.86 0.66\nH 0 -0.86 0.66\n",
        "0 2\nN 0 0 0\nO 0 0 1.15\n",
        "1 1\nN 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n",
        "-1 1\nO 0 0 0\nH 0 0 0.97\n",
        "1 1\nO 0 0 0\nH 0 0.94 0.30\nH 0.81 -0.47 0.30\nH -0.81 -0.47 0.30\n",
        "-1 1\nF 0 0 0\n",
        "1 2\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n"
    };
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
        run_ok("# UHF/STO-3G", CASES[i]);
        run_ok("# PBEPBE/STO-3G", CASES[i]);
        run_ok("# ROHF/STO-3G", CASES[i]);
    }
}

static void t_scf_stress(void) {
    /* Stretched bonds, diradicals, small-gap dimers, twisted ethylene, transition metals, diffuse anions */
    static const char *const STRESS[] = {
        "0 1\nH 0 0 0\nH 0 0 2.5\n",
        "0 1\nH 0 0 0\nH 0 0 4.0\n",
        "0 1\nN 0 0 0\nN 0 0 2.2\n",
        "0 1\nH 0 0 0\nF 0 0 2.2\n",
        "0 1\nF 0 0 0\nF 0 0 2.5\n",
        "0 1\nBe 0 0 0\nBe 0 0 2.45\n",
        "0 1\nC 0 0 0\nC 0 0 1.24\n",
        "0 1\nC 0 0 0.67\nC 0 0 -0.67\nH 0 0.92 1.24\nH 0 -0.92 1.24\nH 0.92 0 -1.24\nH -0.92 0 -1.24\n",
        "0 1\nCu 0 0 0\nH 0 0 1.46\n",
        "0 1\nZn 0 0 0\nO 0 0 1.71\n",
        "1 1\nTi 0 0 0\nH 0 0 1.75\n",
        "-1 1\nC 0 0 0\nN 0 0 1.17\n"
    };
    for (size_t i = 0; i < sizeof(STRESS) / sizeof(STRESS[0]); i++) {
        run_ok("# PBEPBE/STO-3G", STRESS[i]);
        run_ok("# B3LYP/STO-3G", STRESS[i]);
        run_ok("# PBEPBE/STO-3G SCF=Fermi", STRESS[i]);
    }
    run_ok("# UHF/STO-3G Guess=Mix", "0 1\nH 0 0 0\nH 0 0 2.5\n");
    run_ok("# PBEPBE/STO-3G SCF=(QC,Fermi=0.005) Integral=Grid=UltraFine", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# PBEPBE/STO-3G Integral=Grid=SuperFine", "0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n");
}

static void t_nddo_wide(void) {
    static const char *const M[] = {"PM7", "PM6", "AM1", "MNDO", "PM3", "ZINDO", "DFTB"};
    static const char *const G[] = {
        "0 1\nH 0 0 0\nH 0 0 0.74\n",
        "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n",
        "0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n",
        "0 1\nN 0 0 0.11\nH 0 0.94 -0.26\nH 0.81 -0.47 -0.26\nH -0.81 -0.47 -0.26\n",
        "0 1\nC 0 0 0\nO 0 0 1.13\n",
        "0 1\nC 0 0 0\nH 0 0 1.06\nN 0 0 -1.15\n"
    };
    char rt[64];
    for (size_t i = 0; i < sizeof(M) / sizeof(M[0]); i++)
        for (size_t j = 0; j < sizeof(G) / sizeof(G[0]); j++) {
            snprintf(rt, sizeof(rt), "# %s", M[i]);
            run_ok(rt, G[j]);
        }
    /* PM7 sulfur/halogen + Force + Opt + Freq */
    run_ok("# PM7", "0 1\nS 0 0 0.10\nH 0 0.96 -0.92\nH 0 -0.96 -0.92\n");
    run_ok("# PM7 Force", "0 1\nH 0 0 0\nCl 0 0 1.27\n");
    run_ok("# PM7 Opt", "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n");
    run_ok("# PM6 Opt", "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n");
    run_ok("# AM1 Opt", "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n");
    run_ok("# MNDO Opt", "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n");
    run_ok("# PM7 Freq", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    run_ok("# PM7",
        "0 1\nS 0.000 0.000 1.186\nC 0.000 1.239 -0.025\nC 0.000 0.713 -1.298\n"
        "C 0.000 -0.713 -1.298\nC 0.000 -1.239 -0.025\nH 0.000 2.283 0.246\n"
        "H 0.000 1.320 -2.193\nH 0.000 -1.320 -2.193\nH 0.000 -2.283 0.246\n");
}

static void t_posthf_opt(void) {
    static const char *const POST[] = {
        "# MP2/STO-3G", "# MP3/STO-3G", "# MP4/STO-3G", "# CCSD/STO-3G",
        "# CCSD(T)/STO-3G", "# CISD/STO-3G", "# QCISD/STO-3G", "# QCISD(T)/STO-3G",
        "# EOMCCSD/STO-3G", "# CASSCF(2,2)/STO-3G", "# MRCI/STO-3G", "# B2PLYP/STO-3G",
        "# G3", "# CBS-QB3", "# HF/STO-3G Integral=X2C",
        "# B3LYP/STO-3G TD(NStates=2)", "# PBEPBE/STO-3G TD(Triplets,NStates=2)"
    };
    for (size_t i = 0; i < sizeof(POST) / sizeof(POST[0]); i++) {
        run_ok(POST[i], "0 1\nH 0 0 0\nH 0 0 0.74\n");
        run_ok(POST[i], "0 1\nLi 0 0 0\nH 0 0 1.595\n");
    }
    /* Geometry optimization stress cases (far-from-equilibrium geometries) */
    run_ok("# HF/STO-3G Opt", "0 1\nO 0 0 0\nH 0 0.95 0.08\nH 0 -0.95 0.08\n");
    run_ok("# PBEPBE/STO-3G Opt", "0 1\nN 0 0 0\nH 0 1.0 0\nH 0.866 -0.5 0\nH -0.866 -0.5 0.05\n");
    run_ok("# B3LYP/STO-3G Opt", "0 1\nC 0 0 0\nO 0 0 1.35\nH 0 0.94 -0.58\nH 0 -0.94 -0.58\n");
    run_ok("# HF/STO-3G Freq", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    run_ok("# HF/STO-3G Opt=(TS,CalcFC,NoEigenTest)",
        "0 1\nN 0 0 0\nH 0 1.00 0\nH 0.866 -0.50 0\nH -0.866 -0.50 0.02\n");
    run_ok("# HF/STO-3G IRC=(MaxPoints=4,StepSize=10)",
        "0 1\nN 0 0 0\nH 0 1.01 0\nH 0.875 -0.505 0\nH -0.875 -0.505 0\n");
}

static void t_solv_prop(void) {
    static const char *const SOLV[] = {
        "# HF/STO-3G SCRF=(PCM,Solvent=water)",
        "# PBEPBE/STO-3G SCRF=(SMD,Solvent=water)",
        "# HF/STO-3G SCRF=(COSMORS,Solvent=water) Pop=ChelpG Output=MOLDEN Cube=Density",
        "# HF/STO-3G SCRF=(Onsager,Solvent=water) Pop=CM5",
        "# B3LYP/STO-3G SCRF=(PCM,Solvent=dmso) Pop=Hirshfeld",
        "# HF/STO-3G NMR=GIAO Pop=NBO"
    };
    const char *h2o = "0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n";
    for (size_t i = 0; i < sizeof(SOLV) / sizeof(SOLV[0]); i++) run_ok(SOLV[i], h2o);

    char *s1 = run_mem("# rhf/sto-3g stable\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n", 0);
    ASSERT_TRUE(s1 && strstr(s1, "instability") != NULL);
    free(s1);
    char *s2 = run_mem("# rhf/sto-3g stable=opt\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n", 0);
    ASSERT_TRUE(s2 && strstr(s2, "Normal termination") != NULL);
    free(s2);

    char *c = run_mem("#P HF/STO-3G Force Charge\n\nchg\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n\n2.0 0.0 0.0 0.5\n-2.0 1.0 0.0 -0.5\n", 0);
    ASSERT_TRUE(c && strstr(c, "E(RHF) =") != NULL);
    double e = 0.0;
    ASSERT_EQ(sscanf(strstr(c, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9674778141)) < 1e-4);
    free(c);

    char *o = run_mem("#P ONIOM(HF/STO-3G:PM7) Force\n\noniom2\n\n0 1\nC 0 0 0 H\nH 0 1.01 -0.38 H\nH 0.875 -0.505 -0.38 H\nH -0.875 -0.505 -0.38 H\nC 0 0 1.53 L H 1\nH 0 -1.01 1.91 L\nH -0.875 0.505 1.91 L\nH 0.875 0.505 1.91 L\n", 0);
    ASSERT_TRUE(o && strstr(o, "ONIOM: extrapolated energy") != NULL);
    free(o);

    char *m = run_mem("# HF/STO-3G BOMD(MaxPoints=2,StepSize=0.2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(m && strstr(m, "TRJ-Step    2") != NULL);
    free(m);
    char *p = run_mem("# HF/STO-3G PBC\n\nh2_chain\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 3.0 0 0\n", 0);
    ASSERT_TRUE(p && strstr(p, "PBC: unit-cell energy") != NULL);
    free(p);
    char *f = run_mem("#P HF/STO-3G NoSymm Field=Z+50\n\nfld\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(f && strstr(f, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(f, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9663678341)) < 1e-4);
    free(f);
    char *a = run_mem("# HF/STO-3G Freq=ReadIsotopes\n\nD2\n\n0 1\nH 0 0 0\nH 0 0 0.712\n\n298.15 1.0\n2.014102\n2.014102\n", 0);
    ASSERT_TRUE(a && strstr(a, "mass   2.01410") != NULL);
    free(a);
    char *b = run_mem("# HF/STO-3G Counterpoise=2\n\nHe2\n\n0 1 0 1 0 1\nHe(Fragment=1) 0 0 0\nHe(Fragment=2) 0 0 2.5\n", 0);
    ASSERT_TRUE(b && strstr(b, "Counterpoise corrected energy") != NULL && strstr(b, "BSSE energy") != NULL);
    free(b);
}


static void run_xyz_ok(const char *route, int charge, int mult, const char *xyz) {
    const char *p = strchr(xyz, '\n');
    ASSERT_TRUE(p != NULL);
    p = strchr(p + 1, '\n');
    ASSERT_TRUE(p != NULL);
    char inp[8192];
    snprintf(inp, sizeof(inp), "%s\n\ntest\n\n%d %d\n%s\n", route, charge, mult, p + 1);
    char *s = run_mem(inp, 0);
    ASSERT_TRUE(s && strstr(s, "Normal termination") != NULL);
    free(s);
}

static void t_large_mol(void) {
    run_xyz_ok("# PM7", 0, 1, XYZ_C60_FULLERENE);
    run_xyz_ok("# PBEPBE/STO-3G", 0, 1, XYZ_C60_FULLERENE);
    run_xyz_ok("# PM7", 0, 1, XYZ_CORONENE_DIMER);
    run_xyz_ok("# PBEPBE/STO-3G", 0, 1, XYZ_FE_PORPHYRIN_IMID);
    run_xyz_ok("# PM7 Opt", 0, 1, XYZ_GLY7_CHAIN);
    run_xyz_ok("# PM7 Force", 0, 1, XYZ_CALIX4ARENE);
    run_xyz_ok("# PBEPBE/STO-3G", 0, 1, XYZ_MOF5_NODE);
}

int main(int argc, char **argv) {
    (void)argc; (void)argv;
    t_cli_bnr();
    t_cli_err();
    t_bas_mat();
    t_xc_mat();
    t_row2_mol();
    t_spin_ions();
    t_scf_stress();
    t_nddo_wide();
    t_posthf_opt();
    t_solv_prop();
    t_large_mol();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
