/* In-memory end-to-end tests of the g16 Gaussian front end (no temporary files or shell rm). */
#include "g16.h"
#include "test.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define MOL_XYZ_LARGE_ONLY
#include "../drv/mol_xyz.h"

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
    run_ok("# PBE/STO-3G Int=DKH2", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# B3LYP/STO-3G Freq=Raman", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# B3LYP/STO-3G SCRF=PCM Freq", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# B3LYP/STO-3G SCRF=PCM TD", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# PBE/LANL2DZ Freq", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G Polar", "0 1\nH 0 0 0\nH 0 0 0.74\n");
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
    const size_t ng = sizeof(G) / sizeof(G[0]);
    for (size_t i = 0; i < sizeof(F) / sizeof(F[0]); i++) {
        snprintf(rt, sizeof(rt), "# %s/STO-3G", F[i]);
        run_ok(rt, G[0]);
        run_ok(rt, G[(i % (ng - 1)) + 1]);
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
        if (j % 2 == 0)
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
        if (i % 2 == 0)
            run_ok("# PBEPBE/STO-3G", CASES[i]);
        else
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
        if (i == 0 || i == 3 || i == 6)
            run_ok("# B3LYP/STO-3G", STRESS[i]);
        if (i == 1 || i == 4 || i == 11)
            run_ok("# PBEPBE/STO-3G SCF=Fermi", STRESS[i]);
    }
    run_ok("# UHF/STO-3G Guess=Mix", "0 1\nH 0 0 0\nH 0 0 2.5\n");
    run_ok("# PBEPBE/STO-3G SCF=(QC,Fermi=0.005) Integral=Grid=UltraFine", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# PBEPBE/STO-3G Integral=Grid=SuperFine", "0 1\nH 0 0 0\nH 0 0 0.74\n");
}

/* Only PM7 is parameterized (single PM7 table); the rest would silently run PM7 numbers. */
static void t_nddo_wide(void) {
    static const char *const G[] = {
        "0 1\nH 0 0 0\nH 0 0 0.74\n",
        "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n",
        "0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n",
        "0 1\nN 0 0 0.11\nH 0 0.94 -0.26\nH 0.81 -0.47 -0.26\nH -0.81 -0.47 -0.26\n",
        "0 1\nC 0 0 0\nO 0 0 1.13\n",
        "0 1\nC 0 0 0\nH 0 0 1.06\nN 0 0 -1.15\n"
    };
    for (size_t j = 0; j < sizeof(G) / sizeof(G[0]); j++)
        run_ok("# PM7", G[j]);
    /* PM7 sulfur/halogen + Force + Opt + Freq */
    run_ok("# PM7", "0 1\nS 0 0 0.10\nH 0 0.96 -0.92\nH 0 -0.96 -0.92\n");
    run_ok("# PM7 Force", "0 1\nH 0 0 0\nCl 0 0 1.27\n");
    run_ok("# PM7 Opt", "0 1\nO 0 0 0\nH 0 0.8 -0.5\nH 0 -0.8 -0.5\n");
    run_ok("# PM7 Freq", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    /* unparameterized NDDO methods fail loud instead of running PM7 numbers */
    static const char *const REJ[] = { "PM6", "AM1", "MNDO", "PM3", "ZINDO", "INDO", "CNDO", "DFTB", "SCC-DFTB" };
    for (size_t i = 0; i < sizeof(REJ) / sizeof(REJ[0]); i++) {
        char inp[256];
        snprintf(inp, sizeof(inp), "# %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", REJ[i]);
        char *s = run_mem(inp, -1);
        ASSERT_TRUE(s && strstr(s, "Error termination") != NULL);
        ASSERT_TRUE(strstr(s, "Normal termination") == NULL);
        ASSERT_TRUE(strstr(s, "only PM7 is parameterized") != NULL);
        free(s);
    }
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
        "# HF/STO-3G Integral=X2C",
        "# B3LYP/STO-3G TD(NStates=2)", "# PBEPBE/STO-3G TD(Triplets,NStates=2)"
    };
    for (size_t i = 0; i < sizeof(POST) / sizeof(POST[0]); i++) {
        run_ok(POST[i], "0 1\nH 0 0 0\nH 0 0 0.74\n");
        if (i % 3 == 0)
            run_ok(POST[i], "0 1\nLi 0 0 0\nH 0 0 1.595\n");
    }
    /* G3 remains quarantined (fail loud); CBS-QB3 and G4 now run in memory. */
    free(run_mem("# G3\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", -1));
    free(run_mem("# CBS-QB3\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0));
    /* Geometry optimization stress cases (far-from-equilibrium geometries) */
    run_ok("# HF/STO-3G Opt", "0 1\nO 0 0 0\nH 0 0.95 0.08\nH 0 -0.95 0.08\n");
    run_ok("# PBEPBE/STO-3G Opt", "0 1\nH 0 0 0\nH 0 0 0.90\n");
    run_ok("# B3LYP/STO-3G Opt", "0 1\nO 0 0 0.12\nH 0 0.82 -0.47\nH 0 -0.82 -0.47\n");
    run_ok("# HF/STO-3G Freq", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    run_ok("# HF/STO-3G Opt=(TS,CalcFC,NoEigenTest)",
        "0 1\nN 0 0 0\nH 0 1.00 0\nH 0.866 -0.50 0\nH -0.866 -0.50 0.02\n");
    run_ok("# HF/STO-3G IRC=(MaxPoints=4,StepSize=10)",
        "0 1\nN 0 0 0\nH 0 1.01 0\nH 0.875 -0.505 0\nH -0.875 -0.505 0\n");
}

/* Parity-matrix end-to-end pins: every gap keyword fails loud at the log level (Error termination,
 * never Normal termination), while wired no-ops run to Normal termination. Rejects die in the parser,
 * so each case is parse-time fast. The Gen/NMR/NonEq rounds wired accept sides (run_ok pins below);
 * their malformed spellings stay loud in the LOUD pins below. */
static void t_cli_gaps(void) {
    static const char *const REJ[] = {
        "ADMP=DKE",
        "BD",
        "BOMD=NSample",
        "CAS=NPairs",
        "CC=MaxCyc",
        "CI=MaxCyc",
        "CPHF=MaxInv",
        "CubeGen=MO",
        "Density=Transition",
        "DensityFit=InvToler",
        "EOM=NStPIR",
        "Freq=Step",
        "GVB=InHam",
        "Integral=FMMNAtoms",
        "IRCMax=MaxCyc",
        "MM=Switch",
        "ONIOM=ScaleCharge",
        "PBC=NCellMin",
        "Polar=Step",
        "Population=ThreshOrbitals",
        "QCI=MaxCyc",
        "SCF=PtDensity",
        "Symmetry=PG",
        "ZINDO=Add",
        "SCRF=RSolv",
        "SCRF=RMin",
        "SCRF=A0",
        "SCRF=NSph",
        "SCRF=SphereOnH",
        "SCRF=ExtraSph",
        "SCRF=Surface",
        "CPHF=Convergence",
        "EOM=Convergence",
        "CC=Convergence",
        "Cube=MO",
        "Density=Check",
        "Freq=step",
        "SCRF=eps",
    };
    static const char *const H2 = "0 1\nH 0 0 0\nH 0 0 0.74\n";
    char inp[256];
    for (size_t i = 0; i < sizeof(REJ) / sizeof(*REJ); i++) {
        snprintf(inp, sizeof(inp), "# HF/STO-3G %s\n\nt\n\n%s", REJ[i], H2);
        char *s = run_mem(inp, -1);
        ASSERT_TRUE(s && strstr(s, "Error termination") != NULL);
        ASSERT_TRUE(strstr(s, "Normal termination") == NULL);
        free(s);
    }
    run_ok("# HF/STO-3G Density", H2);
    run_ok("# HF/STO-3G Cube=Potential", H2);
    run_ok("# HF/STO-3G Population", H2);
    run_ok("# HF/STO-3G Integral=Grid", H2);
    run_ok("# HF/STO-3G Freq=Analytic", H2);
    run_ok("# HF/STO-3G SCF=(XQC,MaxCycle=64)", H2);
    run_ok("# HF/STO-3G IRCMax(MaxCyc=200)", H2);
    run_ok("# HF/STO-3G SCRF(Eps=78.3553)", H2);
    run_ok("# HF/STO-3G SCRF(Solvent=acetonitrile,EpsInf=1.776)", H2);
    run_ok("# CCSD/STO-3G CC(MaxCyc=200)", H2);
    /* Accept sides of the Gen/NMR/NonEq route rounds (route.c gen/nmr/scrf_opts + test_gjf.c pins):
     * NZCore stages a frozen-core count the HF driver ignores, NMR masking is an output filter, and
     * NonEq equals the unset SCRF default, so every case runs to Normal termination. */
    run_ok("# HF/STO-3G SCRF=NonEquilibrium", H2);
    run_ok("# HF/STO-3G SCRF(NonEquilibrium)", H2);
    run_ok("# HF/STO-3G Gen(NZCore=1)", H2);
    run_ok("# HF/STO-3G NMR(GIAO,NotAtoms=1)", H2);
    /* Malformed sides stay loud end-to-end (same spellings are parse-level rejects in test_gjf.c):
     * bare Gen=NZCore (the reader needs NZCore=N, route.c gen branch), bare NMR=notatoms (masking
     * needs an Atoms=/NotAtoms= selection, route.c nmr branch), and NonEq with a value. */
    static const char *const LOUD[] = { "Gen=NZCore", "NMR=notatoms", "SCRF(NonEq=1)" };
    for (size_t i = 0; i < sizeof(LOUD) / sizeof(*LOUD); i++) {
        snprintf(inp, sizeof(inp), "# HF/STO-3G %s\n\nt\n\n%s", LOUD[i], H2);
        char *s = run_mem(inp, -1);
        ASSERT_TRUE(s && strstr(s, "Error termination") != NULL);
        ASSERT_TRUE(strstr(s, "Normal termination") == NULL);
        free(s);
    }
}
/* End-to-end pins for the reader-backed route caps: tight caps fail loud on stretched H2 (D's recipes),
 * sane caps run to Normal termination, and an Eps override moves the SCRF energy. */
static void t_cli_caps(void) {
    char *c1 = run_mem("# CCSD/STO-3G CC(MaxCyc=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.12\n", -1);
    ASSERT_TRUE(c1 && strstr(c1, "Error termination") != NULL);
    free(c1);
    char *c2 = run_mem("# EOMCCSD/STO-3G EOM(MaxCyc=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.12\n", -1);
    ASSERT_TRUE(c2 && strstr(c2, "Error termination") != NULL);
    free(c2);
    char *c3 = run_mem("# CASSCF(2,2)/STO-3G CAS(MaxCyc=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.12\n", -1);
    ASSERT_TRUE(c3 && strstr(c3, "Error termination") != NULL);
    free(c3);
    char *c4 = run_mem("# CASSCF(2,2)/STO-3G CAS(Convergence=1e10)\n\nt\n\n0 1\nLi 0 0 0\nH 0 0 1.595\n", 0);
    char *c5 = run_mem("# CASSCF(2,2)/STO-3G\n\nt\n\n0 1\nLi 0 0 0\nH 0 0 1.595\n", 0);
    ASSERT_TRUE(c4 && strstr(c4, "Normal termination") != NULL);
    ASSERT_TRUE(c5 && strstr(c5, "Normal termination") != NULL);
    double e4 = 0.0, e5 = 0.0;
    ASSERT_TRUE(strstr(c4, "E_corr =") != NULL && strstr(c5, "E_corr =") != NULL);
    ASSERT_EQ(sscanf(strstr(c4, "E_corr =") + 8, "%lf", &e4), 1);
    ASSERT_EQ(sscanf(strstr(c5, "E_corr =") + 8, "%lf", &e5), 1);
    ASSERT_TRUE(fabs(e4 - e5) > 1e-3);
    free(c4);
    free(c5);
    run_ok("# CCSD/STO-3G CC(Convergence=1e-5)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# EOMCCSD/STO-3G EOM(CCConvergence=1e-5)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# QCISD/STO-3G QCI(Convergence=1e-5)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# CISD/STO-3G CI(Convergence=1e-5)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# CASSCF(2,2)/STO-3G CAS(MaxCyc=200)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G CPHF(MaxCyc=100,MaxInv=100,Grid=Fine) Polar", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G DensityFit(Convergence=1e-9,InvToler=1e-10)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(MaxExtIt=200)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(QConv=1e-7,PDens=1e-7)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(Radii=Bondi)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(Alpha=1.2)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    char *pc = run_mem("# HF/STO-3G PBC(NCellDFT=3,NCellMax=3)\n\nh2_chain\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 3.0 0 0\n", 0);
    ASSERT_TRUE(pc && strstr(pc, "PBC: unit-cell energy") != NULL);
    free(pc);
    char *a = run_mem("# HF/STO-3G ADMP(MaxPoints=1,StepSize=0.5,ElectronMass=0.2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(a && strstr(a, "TRJ-Step    1") != NULL);
    free(a);
    char *e1 = run_mem("# HF/STO-3G SCRF\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    char *e2 = run_mem("# HF/STO-3G SCRF(Eps=2.0)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    ASSERT_TRUE(e1 && strstr(e1, "Normal termination") != NULL);
    ASSERT_TRUE(e2 && strstr(e2, "Normal termination") != NULL);
    double v1 = 0.0, v2 = 0.0;
    ASSERT_TRUE(strstr(e1, "E(RHF) =") != NULL && strstr(e2, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(e1, "E(RHF) =") + 8, "%lf", &v1), 1);
    ASSERT_EQ(sscanf(strstr(e2, "E(RHF) =") + 8, "%lf", &v2), 1);
    ASSERT_TRUE(fabs(v1 - v2) > 1e-6);
    free(e1);
    free(e2);
    char *m0 = run_mem("# HF/STO-3G SCRF(SMD)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    char *m1 = run_mem("# HF/STO-3G SCRF(SMD,RSolv=0.8)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    ASSERT_TRUE(m0 && strstr(m0, "Normal termination") != NULL);
    ASSERT_TRUE(m1 && strstr(m1, "Normal termination") != NULL);
    double u0 = 0.0, u1 = 0.0;
    ASSERT_TRUE(strstr(m0, "E(RHF) =") != NULL && strstr(m1, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(m0, "E(RHF) =") + 8, "%lf", &u0), 1);
    ASSERT_EQ(sscanf(strstr(m1, "E(RHF) =") + 8, "%lf", &u1), 1);
    ASSERT_TRUE(fabs(u0 - u1) > 1e-9);
    free(m0);
    free(m1);
    char *f0 = run_mem("# HF/STO-3G SCRF\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    char *f1 = run_mem("# HF/STO-3G SCRF(RMin=2.0)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    ASSERT_TRUE(f0 && strstr(f0, "Normal termination") != NULL);
    ASSERT_TRUE(f1 && strstr(f1, "Normal termination") != NULL);
    double w0 = 0.0, w1 = 0.0;
    ASSERT_TRUE(strstr(f0, "E(RHF) =") != NULL && strstr(f1, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(f0, "E(RHF) =") + 8, "%lf", &w0), 1);
    ASSERT_EQ(sscanf(strstr(f1, "E(RHF) =") + 8, "%lf", &w1), 1);
    ASSERT_TRUE(fabs(w0 - w1) > 1e-6);
    free(f0);
    free(f1);
}
/* Gap-closure end-to-end pins: ONIOM ScaleCharge moves the embedded energy, CPHF Convergence=1e-30
 * cannot converge (-1) while 1e-3 runs clean, and staged SCRF A0/NSph/SphereOnH/ExtraSph all run. */
static void t_cli_closure(void) {
    static const char *const OMOL = "0 1\nC 0 0 0 H\nH 0 1.01 -0.38 H\nH 0.875 -0.505 -0.38 H\nH -0.875 -0.505 -0.38 H\nC 0 0 1.53 L H 1\nH 0 -1.01 1.91 L\nH -0.875 0.505 1.91 L\nH 0.875 0.505 1.91 L\n";
    char o1[2048], o2[2048];
    snprintf(o1, sizeof(o1), "#P ONIOM(HF/STO-3G:PM7)=EmbedCharge Force\n\noniom2\n\n%s", OMOL);
    snprintf(o2, sizeof(o2), "#P ONIOM(HF/STO-3G:PM7)=EmbedCharge ONIOM(ScaleCharge=2.0) Force\n\noniom2\n\n%s", OMOL);
    char *r1 = run_mem(o1, 0);
    char *r2 = run_mem(o2, 0);
    ASSERT_TRUE(r1 && strstr(r1, "ONIOM: extrapolated energy") != NULL);
    ASSERT_TRUE(r2 && strstr(r2, "ONIOM: extrapolated energy") != NULL);
    double e1 = 0.0, e2 = 0.0;
    ASSERT_EQ(sscanf(strstr(r1, "ONIOM: extrapolated energy =") + 28, "%lf", &e1), 1);
    ASSERT_EQ(sscanf(strstr(r2, "ONIOM: extrapolated energy =") + 28, "%lf", &e2), 1);
    ASSERT_TRUE(fabs(e1 - e2) > 1e-6);
    free(r1);
    free(r2);
    char *c1 = run_mem("# HF/6-31G(d) CPHF(MaxIter=1,Convergence=1e-30) Polar\n\nt\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", -1);
    ASSERT_TRUE(c1 && strstr(c1, "Error termination") != NULL);
    free(c1);
    run_ok("# HF/STO-3G CPHF(Convergence=1e-3) Polar", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(A0=0.5)", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G SCRF(NSph=1)", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    run_ok("# HF/STO-3G SCRF(SphereOnH)", "0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n");
    char *x0 = run_mem("# HF/STO-3G SCRF\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    char *x1 = run_mem("# HF/STO-3G SCRF(ExtraSph)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n0.0 0.0 2.0 1.5\n", 0);
    ASSERT_TRUE(x0 && strstr(x0, "Normal termination") != NULL);
    ASSERT_TRUE(x1 && strstr(x1, "Normal termination") != NULL);
    double v0 = 0.0, v1 = 0.0;
    ASSERT_EQ(sscanf(strstr(x0, "E(RHF) =") + 8, "%lf", &v0), 1);
    ASSERT_EQ(sscanf(strstr(x1, "E(RHF) =") + 8, "%lf", &v1), 1);
    ASSERT_TRUE(fabs(v0 - v1) > 1e-9);
    free(x0);
    free(x1);
    char *a0 = run_mem("# HF/STO-3G SCRF\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    char *a1 = run_mem("# HF/STO-3G SCRF(A0=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(a0 && strstr(a0, "Normal termination") != NULL);
    ASSERT_TRUE(a1 && strstr(a1, "Normal termination") != NULL);
    double w0 = 0.0, w1 = 0.0;
    ASSERT_EQ(sscanf(strstr(a0, "E(RHF) =") + 8, "%lf", &w0), 1);
    ASSERT_EQ(sscanf(strstr(a1, "E(RHF) =") + 8, "%lf", &w1), 1);
    ASSERT_TRUE(fabs(w0 - w1) > 1e-9);
    free(a0);
    free(a1);
    char *n0 = run_mem("# HF/STO-3G SCRF\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    char *n1 = run_mem("# HF/STO-3G SCRF(NSph=1)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    ASSERT_TRUE(n0 && strstr(n0, "Normal termination") != NULL);
    ASSERT_TRUE(n1 && strstr(n1, "Normal termination") != NULL);
    double u0 = 0.0, u1 = 0.0;
    ASSERT_EQ(sscanf(strstr(n0, "E(RHF) =") + 8, "%lf", &u0), 1);
    ASSERT_EQ(sscanf(strstr(n1, "E(RHF) =") + 8, "%lf", &u1), 1);
    ASSERT_TRUE(fabs(u0 - u1) > 1e-9);
    free(n0);
    free(n1);
    char *s0 = run_mem("# HF/STO-3G SCRF\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    char *s1 = run_mem("# HF/STO-3G SCRF(SphereOnH)\n\nw\n\n0 1\nO 0 0 0.117\nH 0 0.757 -0.469\nH 0 -0.757 -0.469\n", 0);
    ASSERT_TRUE(s0 && strstr(s0, "Normal termination") != NULL);
    ASSERT_TRUE(s1 && strstr(s1, "Normal termination") != NULL);
    double q0 = 0.0, q1 = 0.0;
    ASSERT_EQ(sscanf(strstr(s0, "E(RHF) =") + 8, "%lf", &q0), 1);
    ASSERT_EQ(sscanf(strstr(s1, "E(RHF) =") + 8, "%lf", &q1), 1);
    ASSERT_TRUE(fabs(q0 - q1) > 1e-9);
    free(s0);
    free(s1);
}
static void t_solv_prop(void) {
    static const char *const SOLV[] = {
        "# HF/STO-3G SCRF=(PCM,Solvent=water)",
        "# PBEPBE/STO-3G SCRF=(SMD,Solvent=water)",
        "# HF/STO-3G SCRF=(COSMORS,Solvent=water) Pop=ChelpG Output=MOLDEN Cube=Density",
        "# HF/STO-3G SCRF=(Onsager,Solvent=water)",
        "# B3LYP/STO-3G SCRF=(PCM,Solvent=dmso)",
        "# HF/STO-3G NMR=GIAO Pop=NBO"
    };
    const char *h2o = "0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n";
    for (size_t i = 0; i < sizeof(SOLV) / sizeof(SOLV[0]); i++)
        run_ok(SOLV[i], h2o);
    /* Quarantined population and chiroptical stubs must fail loud. */
    {
        char *h = run_mem("#P B3LYP/STO-3G Pop=Hirshfeld\n\nw\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
        ASSERT_TRUE(h && strstr(h, "Extended atomic charges (Hirshfeld):") != NULL && strstr(h, "RMSDP=") != NULL);
        free(h);
        char *c = run_mem("# HF/STO-3G Pop=CM5\n\nw\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
        ASSERT_TRUE(c && strstr(c, "Extended atomic charges (CM5):") != NULL);
        free(c);
        char *m = run_mem("# HF/STO-3G Output=MOLDEN Cube=Density\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
        ASSERT_TRUE(m && strstr(m, "[Molden Format]") != NULL && strstr(m, "[GTO]") != NULL && strstr(m, "[MO]") != NULL && strstr(m, "GDFT Cube file (Density)") != NULL);
        free(m);
        char *w = run_mem("# HF/STO-3G Output=WFN\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
        ASSERT_TRUE(w && strstr(w, "CENTRE ASSIGNMENTS") != NULL && strstr(w, "EXPONENTS") != NULL && strstr(w, "THE SCF ENERGY =") != NULL);
        free(w);
        char *nm = run_mem("# HF/STO-3G NMR\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
        ASSERT_TRUE(nm && strstr(nm, "XX=") != NULL && strstr(nm, "Eigenvalues:") != NULL);
        free(nm);
        char *pc = run_mem("# HF/STO-3G SCRF=(PCM,Solvent=DMF)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
        ASSERT_TRUE(pc && strstr(pc, "Total free energy in solution:") != NULL);
        free(pc);
    }
    free(run_mem("# HF/STO-3G Pop=AIM\n\nw\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", -1));
    free(run_mem("# HF/STO-3G Freq=VCD\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", -1));
    free(run_mem("# HF/STO-3G Freq=ROA\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", -1));
    free(run_mem("# HF/STO-3G NAC\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", -1));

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
    char *m2 = run_mem("# HF/STO-3G BOMD(NTraj=2,MaxPoints=1,StepSize=0.2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(m2 && strstr(m2, "TRJ-Step    1") != NULL);
    free(m2);
    char *m3 = run_mem("# HF/STO-3G ADMP(DKE=0.01,MaxPoints=1,StepSize=0.2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(m3 && strstr(m3, "Ekin=  0.010000") != NULL);
    free(m3);
    char *i1 = run_mem("# HF/STO-3G Int=Acc2E=12\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(i1 && strstr(i1, "E(RHF) =") != NULL);
    free(i1);
    char *p1 = run_mem("# HF/STO-3G Polar(Step=2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(p1 && strstr(p1, "Exact polarizability:") != NULL);
    free(p1);
    char *pm = run_mem("# HF/STO-3G Pop(ThreshOrbitals=2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(pm && strstr(pm, "Condensed to atoms (MO Mulliken weights") != NULL);
    free(pm);
    char *m4 = run_mem("# HF/STO-3G BOMD(NTraj=2,NVT,RTemp=300,MaxPoints=1,StepSize=0.2)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(m4 && strstr(m4, "TRJ-Step    1") != NULL);
    free(m4);
    char *m5 = run_mem("# HF/STO-3G BOMD(NSample=2,Sample=Boltzmann,MaxPoints=1,StepSize=0.2)\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 0.917\n", 0);
    ASSERT_TRUE(m5 && strstr(m5, "TRJ-Step    1") != NULL);
    free(m5);
    char *m6 = run_mem("# HF/STO-3G ADMP(NKE=0.015,ElectronMass=0.15,MaxPoints=1,StepSize=0.2)\n\nhf\n\n0 1\nH 0 0 0\nF 0 0 0.917\n", 0);
    ASSERT_TRUE(m6 && strstr(m6, "Ekin=  0.015000") != NULL);
    free(m6);
    char *fv = run_mem("# HF/STO-3G Freq=(Anharmonic,GVPT2)\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(fv && strstr(fv, "Anharmonic Frequencies (cm**-1):") != NULL && strstr(fv, "Anharmonic Zero-Point Energy =") != NULL);
    free(fv);
    char *fh = run_mem("# HF/STO-3G Freq=(Anharmonic,HDCPT2,RedDim=(1))\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", 0);
    ASSERT_TRUE(fh && strstr(fh, "Anharmonic Frequencies (cm**-1):") != NULL);
    free(fh);
    char *p2 = run_mem("# HF/STO-3G Polar(Step=5)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(p2 && strstr(p2, "Exact polarizability:") != NULL);
    free(p2);
    char *po = run_mem("# HF/STO-3G Pop(Orbitals)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(po && strstr(po, "Condensed to atoms (MO Mulliken weights") != NULL);
    free(po);
    char *i2 = run_mem("# HF/STO-3G Int=(Acc2E=12,BasisTransform=8)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(i2 && strstr(i2, "E(RHF) =") != NULL);
    free(i2);
    char *sf1 = run_mem("# B3LYP/STO-3G SCRF=(Solvent=Water,Surface=ISWIG)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(sf1 && strstr(sf1, "E(RB3LYP) =") != NULL);
    free(sf1);
    char *sf2 = run_mem("# B3LYP/STO-3G SCRF=(Solvent=Water,Surface=SWIG)\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n", 0);
    ASSERT_TRUE(sf2 && strstr(sf2, "E(RB3LYP) =") != NULL);
    free(sf2);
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

static void t_cli_edge(void) {
    /* parser edges through the engine entry: case/whitespace accept, loud rejects fail */
    run_ok("# hF/sTo-3G sP", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    run_ok("# HF/STO-3G\tSP", "0 1\nH 0 0 0\nH 0 0 0.74\n");
    char *d = run_mem("# HF/STO-3G B3LYP/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1);
    ASSERT_TRUE(d && strstr(d, "Error termination") != NULL);
    free(d);
    char *g = run_mem("# HF/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH-Ghost 0 0 3\n", -1);
    ASSERT_TRUE(g && strstr(g, "Error termination") != NULL);
    free(g);
    char *n = run_mem("# HF/Gen\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1);
    ASSERT_TRUE(n && strstr(n, "Error termination") != NULL);
    free(n);
    char *o = run_mem("# ONIOM(HF/STO-3G)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1);
    ASSERT_TRUE(o && strstr(o, "Error termination") != NULL);
    free(o);
}

static void t_cli_cov_ext(void) {
    static const char *JOBS[] = {
        "# hf/sto-3g gfprint gfinput nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
        "# hf/sto-3g gfprint gfinput nosymm\n\nw\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
        "# blyp/sto-3g iop(3/76=0586104139,3/78=0765607656) nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
        "# blyp/sto-3g iop(3/76=0538504615) nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
        "# hf/sto-3g freq nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n",
        "# hf/sto-3g scan nosymm\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\nB 1 2 S 2 0.05\n\n",
        "# hf/sto-3g td=(nstates=2) nosymm\n\nw\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
    };
    for (size_t i = 0; i < sizeof(JOBS) / sizeof(JOBS[0]); i++) {
        char *buf = NULL;
        size_t len = 0;
        ASSERT_EQ(g16_eval_mem(JOBS[i], &buf, &len), 0);
        ASSERT_TRUE(buf != NULL && len > 0 && strstr(buf, "Normal termination") != NULL);
        free(buf);
    }
    char spath[256] = "";
    g16_scratch_path(spath, sizeof(spath));
    ASSERT_TRUE(spath[0] != '\0');
    ASSERT_TRUE(strcmp(g16_func_name(GJF_HF), "HF") == 0);
    ASSERT_TRUE(strcmp(g16_func_name((gjf_func)999), "HF") == 0);
    gjf_job j;
    const char *cur = JOBS[1];
    char err[256] = "";
    ASSERT_EQ(gjf_next(&cur, &j, err, sizeof(err)), 1);
    g16_freq_step(&j);
    ASSERT_TRUE(strstr(j.route, "Freq") != NULL);
    gjf_job jbad = j;
    jbad.func = GJF_HF;
    ASSERT_TRUE(g16_func_open_iop(&jbad, err, sizeof(err)) == NULL);
    cur = JOBS[0];
    ASSERT_EQ(gjf_next(&cur, &j, err, sizeof(err)), 1);
    {
        char *mbuf = NULL;
        size_t mlen = 0;
        FILE *mf = open_memstream(&mbuf, &mlen);
        ASSERT_TRUE(mf != NULL);
        int pv = 0;
        ASSERT_EQ(g16_run_step(mf, &j, NULL, "g16", 1, 1, &pv), 0);
        fclose(mf);
        ASSERT_TRUE(mbuf != NULL && mlen > 0);
        free(mbuf);
    }
    {
        g16_func *hf = g16_func_open(GJF_HF);
        gdft_job gj;
        ASSERT_EQ(g16_job_init(&gj, &j, hf, 1, err, sizeof(err)), 0);
        gdft_ckpt ck = { 0 };
        ASSERT_EQ(g16_same_shells(&j, &gj, &ck), 0);
        int sh_atm[2] = { 0, 1 }, sh_l[2] = { 0, 0 }, sh_np[2] = { 3, 3 };
        double expn[6], coeffs[6];
        const gdft_elem *el = g16_elem(&gj, 1);
        ASSERT_TRUE(el != NULL);
        for (int s = 0; s < 2; s++)
            for (int p = 0; p < 3; p++) {
                expn[3 * s + p] = el->shs[0].expn[p];
                coeffs[3 * s + p] = el->shs[0].coeffs[p];
            }
        ck.nshell = 2;
        ck.sh_atom = sh_atm;
        ck.sh_l = sh_l;
        ck.sh_nprim = sh_np;
        ck.expn = expn;
        ck.coeffs = coeffs;
        ASSERT_EQ(g16_same_shells(&j, &gj, &ck), 1);
        expn[0] *= 2.0;
        ASSERT_EQ(g16_same_shells(&j, &gj, &ck), 0);
        g16_func_close(hf);
    }
    g16_on_td_js(1, 1, 2, 5.0, 1e-4);
    g16_on_freq(NULL, 1, 3);
}
static void t_cli_cp(void) {
    /* Mixed Cart+Z-matrix+X+Variables+Constants+Fragment=1/2+Counterpoise=2 verified against PySCF (< 1e-4 Ha) */
    static const char *HF2_HF = "#p hf/6-31g(d) counterpoise=2 sp\n\nHF dimer\n\n0 1 0 1 0 1\n"
                                "F(Fragment=1) 0  0.000000  0.000000  0.000000\n"
                                "H(Fragment=1) 0  0.000000  0.000000  0.920000\n"
                                "X(Fragment=1) 0  0.000000  1.000000  0.000000\n"
                                "F(Fragment=2) 2  R1        1  180.0  3  0.0\n"
                                "H(Fragment=2) 4  RHF       2  120.0  3  0.0\n"
                                "Variables:\nR1 1.85\nConstants:\nRHF=0.92\n";
    char *o1 = run_mem(HF2_HF, 0);
    ASSERT_TRUE(o1 != NULL);
    const char *p_cp = strstr(o1, "Counterpoise corrected energy");
    const char *p_bs = strstr(o1, "BSSE energy");
    ASSERT_TRUE(p_cp && p_bs && strstr(o1, "Complexation energy (corr)") != NULL);
    double e_cp = 0.0, bsse = 0.0;
    ASSERT_EQ(sscanf(strchr(p_cp, '=') + 1, "%lf", &e_cp), 1);
    ASSERT_EQ(sscanf(strchr(p_bs, '=') + 1, "%lf", &bsse), 1);
    ASSERT_TRUE(fabs(e_cp - (-200.0127931580)) < 1e-4);
    ASSERT_TRUE(fabs(bsse - 0.00220411) < 1e-4);
    free(o1);

    static const char *HF2_B3 = "#p b3lyp/6-31g(d) counterpoise=2 sp\n\nHF dimer B3LYP\n\n0 1 0 1 0 1\n"
                                "F(Fragment=1) 0  0.000000  0.000000  0.000000\n"
                                "H(Fragment=1) 0  0.000000  0.000000  0.920000\n"
                                "X(Fragment=1) 0  0.000000  1.000000  0.000000\n"
                                "F(Fragment=2) 2  R1        1  180.0  3  0.0\n"
                                "H(Fragment=2) 4  RHF       2  120.0  3  0.0\n"
                                "Variables:\nR1 1.85\nConstants:\nRHF=0.92\n";
    char *o2 = run_mem(HF2_B3, 0);
    ASSERT_TRUE(o2 != NULL);
    p_cp = strstr(o2, "Counterpoise corrected energy");
    ASSERT_TRUE(p_cp != NULL && sscanf(strchr(p_cp, '=') + 1, "%lf", &e_cp) == 1);
    ASSERT_TRUE(fabs(e_cp - (-200.8482504269)) < 1e-4);
    free(o2);

    /* Open-shell fragments (doublets) in closed-shell complex */
    char *o3 = run_mem("# HF/STO-3G Counterpoise=2\n\nH2 open frags\n\n0 1 0 2 0 2\nH(Fragment=1) 0 0 0\nH(Fragment=2) 0 0 3.0\n", 0);
    ASSERT_TRUE(o3 && strstr(o3, "Counterpoise corrected energy") != NULL);
    /* Counterpoise must fail loud (Lnk1e, non-zero rc) when SCF does not converge. */
    char *o_fail = run_mem("# HF/6-31G(d) Counterpoise=2 SCF=MaxCycle=1\n\nHF2 unconv\n\n0 1 0 1 0 1\n"
                           "F(Fragment=1) 0 0 0\nH(Fragment=1) 0 0 0.92\nF(Fragment=2) 0 0 3.0\nH(Fragment=2) 0 0 3.92\n", -1);
    ASSERT_TRUE(o_fail && strstr(o_fail, "SCF Error") != NULL && strstr(o_fail, "Counterpoise corrected energy") == NULL);
    free(o_fail);
    /* Post-HF SP (CCSD(T)) must also fail loud on unconverged SCF without printing bogus CCSD(T)= energy. */
    char *o_cc = run_mem("# CCSD(T)/6-31G(d) SCF=MaxCycle=1\n\nh2o_cc_unconv\n\n0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n", -1);
    ASSERT_TRUE(o_cc && strstr(o_cc, "SCF Error") != NULL && strstr(o_cc, "CCSD(T)=") == NULL);
    free(o_cc);
    free(o3);

    /* Verify slipped-parallel benzene dimer b3lyp/aug-cc-pvtz parses and initializes basis cleanly in memory */
    static const char *BENZ_DIMER = "#p b3lyp/aug-cc-pvtz counterpoise=2 sp\n\nBenzene dimer\n\n0 1 0 1 0 1\n"
                                    "C(Fragment=1) 0  0.0000000  1.3932800  0.0000000\n"
                                    "C(Fragment=1) 0  1.2066160  0.6966400  0.0000000\n"
                                    "C(Fragment=1) 0  1.2066160 -0.6966400  0.0000000\n"
                                    "C(Fragment=1) 0  0.0000000 -1.3932800  0.0000000\n"
                                    "C(Fragment=1) 0 -1.2066160 -0.6966400  0.0000000\n"
                                    "C(Fragment=1) 0 -1.2066160  0.6966400  0.0000000\n"
                                    "H(Fragment=1) 0  0.0000000  2.4742400  0.0000000\n"
                                    "H(Fragment=1) 0  2.1427547  1.2371200  0.0000000\n"
                                    "H(Fragment=1) 0  2.1427547 -1.2371200  0.0000000\n"
                                    "H(Fragment=1) 0  0.0000000 -2.4742400  0.0000000\n"
                                    "H(Fragment=1) 0 -2.1427547 -1.2371200  0.0000000\n"
                                    "H(Fragment=1) 0 -2.1427547  1.2371200  0.0000000\n"
                                    "X(Fragment=1) 0  0.0000000  0.0000000  0.0000000\n"
                                    "X(Fragment=2) 13  R1        1   117.0       2   90.0\n"
                                    "C(Fragment=2) 14  1.3932800 13  63.0        1   0.0\n"
                                    "C(Fragment=2) 14  1.3932800 15  60.0       13  -90.0\n"
                                    "C(Fragment=2) 14  1.3932800 15  120.0      16  0.0\n"
                                    "C(Fragment=2) 14  1.3932800 16  120.0      17  0.0\n"
                                    "C(Fragment=2) 14  1.3932800 17  120.0      18  0.0\n"
                                    "C(Fragment=2) 14  1.3932800 18  120.0      19  0.0\n"
                                    "H(Fragment=2) 15  1.0809600 14  180.0      16  0.0\n"
                                    "H(Fragment=2) 16  1.0809600 14  180.0      17  0.0\n"
                                    "H(Fragment=2) 17  1.0809600 14  180.0      18  0.0\n"
                                    "H(Fragment=2) 18  1.0809600 14  180.0      19  0.0\n"
                                    "H(Fragment=2) 19  1.0809600 14  180.0      20  0.0\n"
                                    "H(Fragment=2) 20  1.0809600 14  180.0      15  0.0\n"
                                    "Variables:\nR1 3.8\n";
    gjf_job bj;
    char berr[256] = "";
    const char *cur = BENZ_DIMER;
    ASSERT_EQ(gjf_next(&cur, &bj, berr, sizeof(berr)), 1);
    ASSERT_EQ(bj.natm, 24);
    g16_func *bf = g16_func_open(bj.func);
    ASSERT_TRUE(bf != NULL);
    gdft_job gjob;
    ASSERT_EQ(g16_job_init(&gjob, &bj, bf, 1, berr, sizeof(berr)), 0);
    ASSERT_TRUE(g16_nbas(&bj, &gjob) > 0);
    g16_func_close(bf);
}

/* Verify end-to-end execution of IOp-controlled DFT remixing, double-hybrid PT2, SCF vshift, TD 9/40, and 99/5. */
static void t_cli_iops(void) {
    /* Custom B3LYP built purely via BLYP + IOp(3/76, 3/77, 3/78) matches built-in B3LYP */
    char *log1 = run_mem("# B3LYP/STO-3G SP\n\nh2o\n\n0 1\n"
                         "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n", 0);
    char *log2 = run_mem("# BLYP/STO-3G IOp(3/76=1000002000,3/77=0720008000,3/78=0810010000) SP\n\nh2o\n\n0 1\n"
                         "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n", 0);
    double e1 = 0.0, e2 = 0.0;
    const char *p1 = strstr(log1, "SCF Done:"), *p2 = strstr(log2, "SCF Done:");
    ASSERT_TRUE(p1 && p2);
    ASSERT_EQ(sscanf(strchr(p1, '=') + 1, "%lf", &e1), 1);
    ASSERT_EQ(sscanf(strchr(p2, '=') + 1, "%lf", &e2), 1);
    ASSERT_NEAR(e1, e2, 5e-5);
    /* TD-DFT with IOp(9/40=4), SCF level shift IOp(5/14=150), Pop=None IOp(6/7=1), and NoArchive IOp(99/5=0) */
    char *log3 = run_mem("# HF/STO-3G TD(NStates=2) IOp(5/14=150,6/7=1,9/40=4,99/5=0)\n\nh2o\n\n0 1\n"
                         "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n", 0);
    ASSERT_TRUE(strstr(log3, "Excited State   1:") != NULL);
    ASSERT_TRUE(strstr(log3, "Population analysis using the SCF Density.") == NULL);
    ASSERT_TRUE(strstr(log3, "1\\1\\") == NULL);
    /* Custom double-hybrid B2PLYP via IOp(3/76,3/78,3/131) matches built-in B2PLYP */
    char *log4 = run_mem("# B2PLYP/STO-3G SP\n\nh2\n\n0 1\nH 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n", 0);
    char *log5 = run_mem("# BLYP/STO-3G IOp(3/76=0470005300,3/78=0730007300,3/131=2700) SP\n\nh2\n\n0 1\n"
                         "H 0.0 0.0 0.0\nH 0.0 0.0 0.74\n\n", 0);
    double e4 = 0.0, e5 = 0.0;
    const char *p4 = strstr(log4, "E(B2PLYP) ="), *p5 = strstr(log5, "E(B2PLYP) =");
    if (!p4)
        p4 = strstr(log4, "SCF Done:");
    if (!p5)
        p5 = strstr(log5, "SCF Done:");
    ASSERT_TRUE(p4 && p5);
    ASSERT_EQ(sscanf(strchr(p4, '=') + 1, "%lf", &e4), 1);
    ASSERT_EQ(sscanf(strchr(p5, '=') + 1, "%lf", &e5), 1);
    ASSERT_NEAR(e4, e5, 5e-5);
    /* IOp(5/13=1) allows Force/non-SP to continue on SCF non-convergence */
    char *log6 = run_mem("# HF/STO-3G Force IOp(5/7=1,5/13=1)\n\nh2o\n\n0 1\n"
                         "O 0.0 0.0 0.1173\nH 0.0 0.7572 -0.4692\nH 0.0 -0.7572 -0.4692\n\n", 0);
    ASSERT_TRUE(strstr(log6, "Normal termination") != NULL);
    free(log1), free(log2), free(log3), free(log4), free(log5), free(log6);
}

int main(int argc, char **argv) {
    GDFT_TEST_RUN(argc, argv,
        GDFT_TEST_CASE(t_cli_bnr),
        GDFT_TEST_CASE(t_cli_err),
        GDFT_TEST_CASE(t_bas_mat),
        GDFT_TEST_CASE(t_xc_mat),
        GDFT_TEST_CASE(t_row2_mol),
        GDFT_TEST_CASE(t_spin_ions),
        GDFT_TEST_CASE(t_scf_stress),
        GDFT_TEST_CASE(t_nddo_wide),
        GDFT_TEST_CASE(t_posthf_opt),
        GDFT_TEST_CASE(t_solv_prop),
        GDFT_TEST_CASE(t_cli_gaps),
        GDFT_TEST_CASE(t_cli_closure),
        GDFT_TEST_CASE(t_cli_edge),
        GDFT_TEST_CASE(t_cli_caps),
        GDFT_TEST_CASE(t_cli_cov_ext),
        GDFT_TEST_CASE(t_cli_cp),
        GDFT_TEST_CASE(t_cli_iops));
}
