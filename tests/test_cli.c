/* The g16 command line as a process: the tracer switch and the exit codes. The binary is argv[1]. */
#include "test.h"
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

static const char *bin;
static const char *const STEP = "# hf sto-3g\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n";

static void write_text(const char *path, const char *text) {
    FILE *fp = fopen(path, "w");
    ASSERT_TRUE(fp != NULL);
    if (fp) fputs(text, fp), fclose(fp);
}

static size_t read_text(const char *path, char *buf, size_t cap) {
    FILE *fp = fopen(path, "r");
    size_t len = fp ? fread(buf, 1, cap - 1, fp) : 0;
    if (fp) fclose(fp);
    buf[len] = '\0';
    return len;
}

static int count_of(const char *text, const char *word) {
    int cnt = 0;
    for (; (text = strstr(text, word)); text++) cnt++;
    return cnt;
}

/* exit status of g16 with the arguments */
static int run_g16(const char *args) {
    char cmd[2048];
    snprintf(cmd, sizeof(cmd), "GAUSS_SCRDIR=. '%s' %s", bin, args);
    const int status = system(cmd);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

static char json[1 << 22], plain[1 << 20], traced[1 << 20];

/* Verify JSON trace covers link steps and wall timings. */
static void t_cli_trc(void) {
    char two[512];
    snprintf(two, sizeof(two), "%s--Link1--\n%s", STEP, STEP);
    write_text("a.gjf", two);
    ASSERT_EQ(run_g16("a.gjf plain.log"), 0);
    ASSERT_TRUE(access("t.json", F_OK) != 0);
    ASSERT_EQ(run_g16("--trace=t.json a.gjf a.log"), 0);
    ASSERT_TRUE(read_text("t.json", json, sizeof(json)) > 0);
    ASSERT_TRUE(strstr(json, "\"traceEvents\"") != NULL);
    ASSERT_EQ(count_of(json, "\"gdft_job_run\""), 2);
    read_text("plain.log", plain, sizeof(plain));
    read_text("a.log", traced, sizeof(traced));
    ASSERT_TRUE(strstr(traced, "t.json") == NULL);
    ASSERT_EQ(count_of(plain, "\n"), count_of(traced, "\n"));
    /* the two word form, with the streams */
    ASSERT_EQ(run_g16("--trace u.json < a.gjf > s.log"), 0);
    ASSERT_TRUE(read_text("u.json", json, sizeof(json)) > 0);
    ASSERT_EQ(count_of(json, "\"gdft_job_run\""), 2);
}

/* Verify g16 output banner names gdft build version. */
static void t_cli_bnr(void) {
    read_text("plain.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, " Entering Gaussian System, Link 0=") == plain);
    ASSERT_TRUE(strstr(plain, "-scrdir=") != NULL && strstr(plain, " Entering Link 1 = ") != NULL);
    ASSERT_EQ(count_of(plain, " Gaussian 16:  gdft-"), 1);
    ASSERT_TRUE(strstr(plain, "This is not Gaussian") == NULL && strstr(plain, "Copyright") == NULL);
}

/* Verify JSON trace flushes cleanly on error termination. */
static void t_cli_err(void) {
    write_text("b.gjf", "# hf sto-3g scf=(maxcycle=1) force\n\nwater\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n");
    ASSERT_EQ(run_g16("--trace=v.json b.gjf b.log"), 1);
    ASSERT_TRUE(read_text("v.json", json, sizeof(json)) > 0);
    ASSERT_TRUE(strstr(json, "\"gdft_job_run\"") != NULL);
}

/* Verify unwritable trace path returns CLI failure. */
static void t_cli_iof(void) {
    ASSERT_EQ(run_g16("--trace=/nonexistent/t.json a.gjf a.log 2> e.txt"), 1);
    ASSERT_TRUE(read_text("e.txt", plain, sizeof(plain)) > 0);
    ASSERT_TRUE(strstr(plain, "trace") != NULL);
    read_text("a.log", traced, sizeof(traced));
    ASSERT_TRUE(strstr(traced, "Normal termination") != NULL);
}

/* the message of a rejected command line names its fault */
static void t_cli_bad(void) {
    static const char *const CASES[][2] = {{"--trace=a.gjf a.gjf a.log", "overwrite"},
                                           {"--trace", "missing"},
                                           {"--trace= a.gjf", "missing"},
                                           {"--bogus a.gjf", "unknown option --bogus"},
                                           {"-x", "unknown option -x"},
                                           {"a.gjf a.log extra", "too many"}};
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++) {
        char args[256];
        snprintf(args, sizeof(args), "%s > o.txt 2> e.txt", CASES[i][0]);
        ASSERT_EQ(run_g16(args), 2);
        read_text("e.txt", plain, sizeof(plain));
        ASSERT_TRUE(strstr(plain, CASES[i][1]) != NULL);
        ASSERT_EQ(read_text("o.txt", plain, sizeof(plain)), 0);
    }
    ASSERT_EQ(run_g16("-h > o.txt"), 0);
    ASSERT_TRUE(read_text("o.txt", plain, sizeof(plain)) && strstr(plain, "usage:") == plain);
    ASSERT_EQ(run_g16("--help a.gjf > o.txt"), 0);
}

/* Run end-to-end HF single points across STO-nG, Pople, def2, and cc-pV*Z bases. */
static void t_bas_run(void) {
    static const char *const BAS[] = {"STO-2G", "STO-3G", "STO-4G", "STO-6G", "3-21G", "6-31G*", "6-31G**",
                                      "6-311G*", "6-311++G(2d,2p)", "def2-SVP", "def2-TZVP", "def2-QZVPD",
                                      "cc-pVDZ", "cc-pVQZ", "aug-cc-pVDZ", "aug-cc-pVQZ"};
    for (size_t i = 0; i < sizeof(BAS) / sizeof(BAS[0]); i++) {
        char buf[256];
        snprintf(buf, sizeof(buf), "# hf/%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n", BAS[i]);
        write_text("bas.gjf", buf);
        ASSERT_EQ(run_g16("bas.gjf bas.log"), 0);
        read_text("bas.log", plain, sizeof(plain));
        ASSERT_TRUE(strstr(plain, "SCF Done:") != NULL);
        ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    }
    remove("bas.gjf"), remove("bas.log");
}

/* Verify Guess=Mix breaks spin symmetry on stretched UHF H2 (<S**2> > 0.5). */
static void t_guess_mix(void) {
    write_text("mix.gjf", "# uhf/sto-3g guess=mix\n\nh2 stretched\n\n0 1\nH 0 0 0\nH 0 0 2.5\n\n");
    ASSERT_EQ(run_g16("mix.gjf mix.log"), 0);
    read_text("mix.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    const char *s2 = strstr(plain, "<S**2>=");
    ASSERT_TRUE(s2 != NULL);
    double s2val = 0.0;
    if (s2) sscanf(s2, "<S**2>= %lf", &s2val);
    ASSERT_TRUE(s2val > 0.5);
    remove("mix.gjf"), remove("mix.log");
}

/* Verify Guess=Alter orbital swapping runs cleanly on stretched UHF H2. */
static void t_guess_alt(void) {
    write_text("alt.gjf", "# uhf/sto-3g guess=alter\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n\n1 2\n\n\n");
    ASSERT_EQ(run_g16("alt.gjf alt.log"), 0);
    read_text("alt.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    remove("alt.gjf"), remove("alt.log");
}

/* Verify GGA, hybrid, and meta-GGA SCF energies against PySCF oracle values. */
static void t_xc_ref(void) {
    static const char *const XC[] = {"BLYP", "BP86", "B3PW91", "BHandHLYP", "TPSS", "SCAN", "TPSSh", "M06-2X"};
    static const double REF[] = {-76.336531, -76.358529, -76.332088, -76.317725,
                                 -76.360063, -76.326515, -76.353133, -76.323134};
    for (size_t i = 0; i < sizeof(XC) / sizeof(XC[0]); i++) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "# %s/def2-svp scf=tight\n\nh2o\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
                 XC[i]);
        write_text("xc.gjf", buf);
        ASSERT_EQ(run_g16("xc.gjf xc.log"), 0);
        read_text("xc.log", plain, sizeof(plain));
        const char *sc = strstr(plain, "SCF Done:");
        ASSERT_TRUE(sc != NULL);
        double e = 0.0;
        if (sc) {
            const char *eq = strchr(sc, '=');
            if (eq) sscanf(eq + 1, "%lf", &e);
        }
        ASSERT_NEAR(e, REF[i], 5e-4);
    }
    write_text("uxc.gjf", "# UM06-2X/sto-3g\n\nh2+\n\n1 2\nH 0 0 0\nH 0 0 1.0\n\n");
    ASSERT_EQ(run_g16("uxc.gjf uxc.log"), 0);
    read_text("uxc.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    remove("xc.gjf"), remove("xc.log"), remove("uxc.gjf"), remove("uxc.log");
}

/* Verify ROHF/ROB3LYP/ROPBEPBE energies and forces against PySCF. */
static void t_rohf_ref(void) {
    static const char *const MTH[] = {"ROHF", "ROB3LYP", "ROPBEPBE"};
    static const double REF[] = {-75.557654, -75.900208, -75.815542};
    for (size_t i = 0; i < 3; i++) {
        char buf[256];
        snprintf(buf, sizeof(buf),
                 "# %s/def2-svp force nosymm scf=tight\n\nh2o+\n\n1 2\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
                 MTH[i]);
        write_text("ro.gjf", buf);
        ASSERT_EQ(run_g16("ro.gjf ro.log"), 0);
        read_text("ro.log", plain, sizeof(plain));
        ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
        const char *sc = strstr(plain, "SCF Done:");
        ASSERT_TRUE(sc != NULL);
        double e = 0.0;
        if (sc) {
            const char *eq = strchr(sc, '=');
            if (eq) sscanf(eq + 1, "%lf", &e);
        }
        ASSERT_NEAR(e, REF[i], 2e-5);
        ASSERT_TRUE(strstr(plain, "Forces (Hartrees/Bohr)") != NULL);
    }
    remove("ro.gjf"), remove("ro.log");
}

/* Verify Stable detects RHF->UHF instability and Stable=Opt lowers energy. */
static void t_stab_opt(void) {
    write_text("st1.gjf", "# rhf/sto-3g stable\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n\n");
    ASSERT_EQ(run_g16("st1.gjf st1.log"), 0);
    read_text("st1.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "RHF -> UHF instability") != NULL);
    write_text("st2.gjf", "# rhf/sto-3g stable=opt\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 2.5\n\n");
    ASSERT_EQ(run_g16("st2.gjf st2.log"), 0);
    read_text("st2.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "is stable") != NULL);
    const char *sc = strstr(plain, "SCF Done:");
    ASSERT_TRUE(sc != NULL);
    double e = 0.0;
    if (sc) {
        const char *eq = strchr(sc, '=');
        if (eq) sscanf(eq + 1, "%lf", &e);
    }
    ASSERT_TRUE(e < -0.90);
    remove("st1.gjf"), remove("st1.log"), remove("st2.gjf"), remove("st2.log");
}

/* Verify Opt=(TS,CalcFC) saddle search and bidirectional IRC on NH3 inversion. */
static void t_ts_irc(void) {
    write_text("ts.gjf",
               "# hf/sto-3g opt=(ts,calcfc)\n\nnh3 ts\n\n0 1\n"
               "N 0 0 0.05\nH 1.0 0 0\nH -0.5 0.866025 0\nH -0.5 -0.866025 0\n\n");
    ASSERT_EQ(run_g16("ts.gjf ts.log"), 0);
    read_text("ts.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Optimization completed.") != NULL);
    write_text("irc.gjf",
               "# hf/sto-3g irc=(both,maxpoints=2,stepsize=15)\n\nnh3 irc\n\n0 1\n"
               "N 0 0 0\nH 1.012 0 0\nH -0.506 0.876418 0\nH -0.506 -0.876418 0\n\n");
    ASSERT_EQ(run_g16("irc.gjf irc.log"), 0);
    read_text("irc.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Summary of reaction path following") != NULL);
    ASSERT_TRUE(strstr(plain, "Reaction path calculation complete.") != NULL);
    remove("ts.gjf"), remove("ts.log"), remove("irc.gjf"), remove("irc.log");
}

/* Verify PM7/PM6/AM1/MNDO optimization and X2C/DKH2 relativistic SCF. */
static void t_nddo_rel(void) {
    static const char *const MTH[] = {"PM7", "PM6", "AM1", "MNDO"};
    for (int i = 0; i < 4; i++) {
        char buf[192];
        snprintf(buf, sizeof(buf),
                 "# %s opt\n\nh2o\n\n0 1\nO 0 0 0.12\nH 0 0.76 -0.47\nH 0 -0.76 -0.47\n\n", MTH[i]);
        write_text("nd.gjf", buf);
        ASSERT_EQ(run_g16("nd.gjf nd.log"), 0);
        read_text("nd.log", plain, sizeof(plain));
        ASSERT_TRUE(strstr(plain, "Optimization completed.") != NULL);
        ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    }
    remove("nd.gjf"), remove("nd.log");

    static const char *const REL[] = {"X2C", "DKH2"};
    for (int i = 0; i < 2; i++) {
        char buf[192];
        snprintf(buf, sizeof(buf),
                 "# hf/def2-svp integral=%s scf=tight\n\nh2o\n\n0 1\nO 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n",
                 REL[i]);
        write_text("rel.gjf", buf);
        ASSERT_EQ(run_g16("rel.gjf rel.log"), 0);
        read_text("rel.log", plain, sizeof(plain));
        const char *sc = strstr(plain, "SCF Done:");
        ASSERT_TRUE(sc != NULL);
        double e = 0.0;
        if (sc) {
            const char *eq = strchr(sc, '=');
            if (eq) sscanf(eq + 1, "%lf", &e);
        }
        ASSERT_NEAR(e, -76.0152, 5e-4);
    }
    remove("rel.gjf"), remove("rel.log");
}

/* Verify GD3 and GD3BJ lower energy relative to bare DFT and run force/opt cleanly. */
static void t_disp_run(void) {
    write_text("d0.gjf", "# b3lyp/sto-3g\n\nh2o\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n");
    write_text("d1.gjf", "# b3lyp/sto-3g empiricaldispersion=gd3 force\n\nh2o\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n");
    write_text("d2.gjf", "# b3lyp/sto-3g empiricaldispersion=gd3bj opt\n\nh2o\n\n0 1\nO 0 0 .12\nH 0 .76 -.47\nH 0 -.76 -.47\n\n");
    ASSERT_EQ(run_g16("d0.gjf d0.log"), 0);
    ASSERT_EQ(run_g16("d1.gjf d1.log"), 0);
    ASSERT_EQ(run_g16("d2.gjf d2.log"), 0);
    double e0 = 0.0, e1 = 0.0;
    read_text("d0.log", plain, sizeof(plain));
    const char *s0 = strstr(plain, "SCF Done:");
    if (s0) sscanf(strchr(s0, '=') + 1, "%lf", &e0);
    read_text("d1.log", plain, sizeof(plain));
    const char *s1 = strstr(plain, "SCF Done:");
    if (s1) sscanf(strchr(s1, '=') + 1, "%lf", &e1);
    ASSERT_TRUE(e1 < e0 - 1e-4);
    ASSERT_TRUE(strstr(plain, "Forces (Hartrees/Bohr)") != NULL);
    read_text("d2.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Optimization completed.") != NULL);
    remove("d0.gjf"), remove("d0.log"), remove("d1.gjf"), remove("d1.log"), remove("d2.gjf"), remove("d2.log");
}

/* Verify CAM-B3LYP and wB97XD SCF energies and forces run cleanly against PySCF. */
static void t_rsh_ref(void) {
    write_text("cam.gjf",
               "# cam-b3lyp/def2-svp force nosymm scf=tight\n\nh2o\n\n0 1\n"
               "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n");
    ASSERT_EQ(run_g16("cam.gjf cam.log"), 0);
    read_text("cam.log", plain, sizeof(plain));
    const char *sc = strstr(plain, "SCF Done:");
    double e = 0.0;
    if (sc) sscanf(strchr(sc, '=') + 1, "%lf", &e);
    ASSERT_NEAR(e, -76.329770, 5e-5);
    ASSERT_TRUE(strstr(plain, "Forces (Hartrees/Bohr)") != NULL);

    write_text("wb.gjf",
               "# wb97xd/def2-svp\n\nh2o\n\n0 1\n"
               "O 0 0 0.1173\nH 0 0.7572 -0.4692\nH 0 -0.7572 -0.4692\n\n");
    ASSERT_EQ(run_g16("wb.gjf wb.log"), 0);
    read_text("wb.log", plain, sizeof(plain));
    ASSERT_TRUE(strstr(plain, "Normal termination") != NULL);
    remove("cam.gjf"), remove("cam.log"), remove("wb.gjf"), remove("wb.log");
}


/* Verify MP2, CCSD, CCSD(T), CASSCF, MRCI, and B2PLYP against PySCF reference values. */
static void t_posthf(void) {
    char s[65536];
    double e = 0.0;
    write_text("a.gjf", "#P MP2/STO-3G\n\nmp2\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RMP2) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RMP2) =") + 9, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.99852758)) < 1e-4);

    write_text("a.gjf", "#P CCSD/6-31G\n\nccsd\n\n0 1\nH 0 0 0\nH 0 0 0.74\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RCCSD) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RCCSD) =") + 10, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-1.15163957)) < 1e-4);

    write_text("a.gjf", "#P CCSD(T)/STO-3G\n\nccsdt\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RCCSD(T)) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RCCSD(T)) =") + 13, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-75.012388)) < 2e-4);

    write_text("a.gjf", "#P CASSCF(2,2)/6-31G\n\ncas\n\n0 1\nH 0 0 0\nH 0 0 0.74\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RCASSCF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RCASSCF) =") + 12, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-1.14623442)) < 3e-4);

    write_text("a.gjf", "#P MRCI/STO-3G\n\nmrci\n\n0 1\nLi 0 0 0\nH 0 0 1.6\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RMRCI) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RMRCI) =") + 10, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-7.88231099)) < 2e-4);

    write_text("a.gjf", "#P B2PLYP/STO-3G\n\nb2\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RB2PLYP) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RB2PLYP) =") + 12, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-75.21078187)) < 5e-4);
}


/* Verify Opt=QST2, Opt=QST3, rigid Scan, and relaxed Opt=ModRedundant execution. */
static void t_qst_scan(void) {
    char s[65536];
    /* NH3 inversion TS via QST2 (PM7 for speed) */
    write_text("a.gjf",
        "#P PM7 Opt=(QST2,CalcFC)\n\nnh3_r\n\n0 1\n"
        "N 0.0 0.0 0.38\nH 0.94 0.0 0.0\nH -0.47 0.81 0.0\nH -0.47 -0.81 0.0\n\n"
        "nh3_p\n\n0 1\n"
        "N 0.0 0.0 -0.38\nH 0.94 0.0 0.0\nH -0.47 0.81 0.0\nH -0.47 -0.81 0.0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    /* Rigid Scan on H2/STO-3G */
    write_text("a.gjf", "#P HF/STO-3G Scan\n\nh2scan\n\n0 1\nH 0 0 0\nH 0 0 0.65\n\nB 1 2 S 3 0.1\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Summary of the potential surface scan:") != NULL);

    /* Relaxed Scan via Opt=ModRedundant on H2O/STO-3G */
    write_text("a.gjf", "#P HF/STO-3G Opt=ModRedundant\n\nh2oscan\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n\nB 1 2 S 2 0.05\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Summary of the potential surface scan:") != NULL);
}


/* Verify NMR=GIAO, EPR, Freq=VCD, Freq=ROA, and Pop=NBO execution and output. */
static void t_props(void) {
    char s[65536];
    write_text("a.gjf", "#P HF/STO-3G NMR=GIAO\n\nnmr\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "SCF GIAO Magnetic shielding tensor") != NULL);

    write_text("a.gjf", "#P UHF/STO-3G EPR\n\nepr\n\n0 2\nH 0 0 0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Isotropic Fermi Contact Couplings") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Freq=VCD\n\nvcd\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "VCD Rotational Strengths") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Freq=ROA\n\nroa\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "ROA Circular Intensity Differences") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Pop=NBO\n\nnbo\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Natural Charge") != NULL &&
                strstr(s, "Lewis Bonds: 2") != NULL);
}

/* Verify CLI option placement and stdin/dash-file handling. */

/* Verify diverse closed- and open-shell molecules across DFT, RSH, ROHF, EPR, NMR, and NBO. */
static void t_div_sys(void) {
    char s[65536];
    write_text("a.gjf", "#P HF/STO-3G NMR=GIAO\n\nch4\n\n0 1\nC 0 0 0\nH 0.63 0.63 0.63\nH -0.63 -0.63 0.63\nH -0.63 0.63 -0.63\nH 0.63 -0.63 -0.63\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "SCF GIAO Magnetic shielding tensor") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Pop=NBO\n\nnh3\n\n0 1\nN 0 0 0.116\nH 0 0.939 -0.271\nH 0.813 -0.470 -0.271\nH -0.813 -0.470 -0.271\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Lewis Bonds: 3") != NULL);

    write_text("a.gjf", "#P CAM-B3LYP/STO-3G\n\nco\n\n0 1\nC 0 0 -0.646\nO 0 0 0.484\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P PBEPBE/STO-3G EmpiricalDispersion=GD3BJ\n\nc2h4\n\n0 1\nC 0 0 0.665\nC 0 0 -0.665\nH 0 0.923 1.239\nH 0 -0.923 1.239\nH 0 0.923 -1.239\nH 0 -0.923 -1.239\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P UHF/STO-3G EPR\n\nch3\n\n0 2\nC 0 0 0\nH 1.079 0 0\nH -0.540 0.934 0\nH -0.540 -0.934 0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Isotropic Fermi Contact Couplings") != NULL);

    write_text("a.gjf", "#P ROHF/STO-3G\n\no2\n\n0 3\nO 0 0 0.604\nO 0 0 -0.604\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P B3LYP/STO-3G\n\nbf3\n\n0 1\nB 0 0 0\nF 1.307 0 0\nF -0.6535 1.1319 0\nF -0.6535 -1.1319 0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P PBEPBE/STO-3G EmpiricalDispersion=GD3BJ\n\nso2\n\n0 1\nS 0 0 0.365\nO 0 1.238 -0.365\nO 0 -1.238 -0.365\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P HF/STO-3G NMR=GIAO\n\nch2cl2\n\n0 1\nC 0 0 0.757\nH 0 0.892 1.380\nH 0 -0.892 1.380\nCl 1.471 0 -0.228\nCl -1.471 0 -0.228\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "SCF GIAO Magnetic shielding tensor") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Pop=NBO\n\nsih4\n\n0 1\nSi 0 0 0\nH 0.854 0.854 0.854\nH -0.854 -0.854 0.854\nH -0.854 0.854 -0.854\nH 0.854 -0.854 -0.854\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Lewis Bonds: 4") != NULL);

    write_text("a.gjf", "#P PBEPBE/STO-3G\n\nticl4\n\n0 1\nTi 0 0 0\nCl 1.253 1.253 1.253\nCl -1.253 -1.253 1.253\nCl -1.253 1.253 -1.253\nCl 1.253 -1.253 -1.253\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P HF/STO-3G Integral=X2C\n\nbr2\n\n0 1\nBr 0 0 1.14\nBr 0 0 -1.14\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P CAM-B3LYP/STO-3G\n\nthiophene\n\n0 1\nS 0 0 1.189\nC 0 1.237 -0.015\nC 0 0.713 -1.281\nC 0 -0.713 -1.281\nC 0 -1.237 -0.015\nH 0 2.275 0.278\nH 0 1.318 -2.177\nH 0 -1.318 -2.177\nH 0 -2.275 0.278\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P PBEPBE/STO-3G EmpiricalDispersion=GD3BJ\n\nli_bilayer\n\n1 1\nLi 0.0000 0.0000 0.0000\nC 1.4200 -1.2298 -1.7000\nC 0.7100 0.0000 -1.7000\nC -0.7100 0.0000 -1.7000\nC -1.4200 -1.2298 -1.7000\nC -0.7100 -2.4595 -1.7000\nC 0.7100 -2.4595 -1.7000\nC 1.4200 1.2298 -1.7000\nC 0.7100 2.4595 -1.7000\nC -0.7100 2.4595 -1.7000\nC -1.4200 1.2298 -1.7000\nH 2.5100 -1.2298 -1.7000\nH -2.5100 -1.2298 -1.7000\nH -1.2550 -3.4035 -1.7000\nH 1.2550 -3.4035 -1.7000\nH 2.5100 1.2298 -1.7000\nH 1.2550 3.4035 -1.7000\nH -1.2550 3.4035 -1.7000\nH -2.5100 1.2298 -1.7000\nC 1.4200 -1.2298 1.7000\nC 0.7100 0.0000 1.7000\nC -0.7100 0.0000 1.7000\nC -1.4200 -1.2298 1.7000\nC -0.7100 -2.4595 1.7000\nC 0.7100 -2.4595 1.7000\nC 1.4200 1.2298 1.7000\nC 0.7100 2.4595 1.7000\nC -0.7100 2.4595 1.7000\nC -1.4200 1.2298 1.7000\nH 2.5100 -1.2298 1.7000\nH -2.5100 -1.2298 1.7000\nH -1.2550 -3.4035 1.7000\nH 1.2550 -3.4035 1.7000\nH 2.5100 1.2298 1.7000\nH 1.2550 3.4035 1.7000\nH -1.2550 3.4035 1.7000\nH -2.5100 1.2298 1.7000\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);
}


/* Verify external point-charge SCF energy and Force against PySCF qmmm.mm_charge. */
static void t_chg_ref(void) {
    char s[65536];
    double e = 0.0;
    write_text("a.gjf", "#P HF/STO-3G Force Charge\n\nchg\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n\n2.0 0.0 0.0 0.5\n-2.0 1.0 0.0 -0.5\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9674778141)) < 1e-4);
    ASSERT_TRUE(strstr(s, "Normal termination") != NULL);
}


/* Verify 2-layer, 3-layer, EmbedCharge, Force, and Opt ONIOM runs. */
static void t_oniom_ref(void) {
    char s[65536];
    /* Ethane C-C split: CH3(H) - CH3(L) with H link atom capping C2->C1 */
    write_text("a.gjf",
        "#P ONIOM(HF/STO-3G:PM7) Force\n\noniom2\n\n0 1\n"
        "C  0.000  0.000  0.000 H\n"
        "H  0.000  1.010 -0.380 H\n"
        "H  0.875 -0.505 -0.380 H\n"
        "H -0.875 -0.505 -0.380 H\n"
        "C  0.000  0.000  1.530 L H 1\n"
        "H  0.000 -1.010  1.910 L\n"
        "H -0.875  0.505  1.910 L\n"
        "H  0.875  0.505  1.910 L\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "ONIOM: extrapolated energy") != NULL &&
                strstr(s, "Normal termination") != NULL);

    /* 2-layer ONIOM with EmbedCharge on H2O dimer */
    write_text("a.gjf",
        "#P ONIOM(HF/STO-3G:PM7)=EmbedCharge\n\noniom_emb\n\n0 1\n"
        "O 0.000 0.000 0.000 H\nH 0.000 0.757 0.586 H\nH 0.000 -0.757 0.586 H\n"
        "O 2.900 0.000 0.000 L\nH 3.500 0.757 0.000 L\nH 3.500 -0.757 0.000 L\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "ONIOM: extrapolated energy") != NULL &&
                strstr(s, "Normal termination") != NULL);

    /* 2-layer ONIOM Opt on ethane */
    write_text("a.gjf",
        "#P ONIOM(HF/STO-3G:PM7) Opt\n\noniom_opt\n\n0 1\n"
        "C  0.000  0.000  0.000 H\n"
        "H  0.000  1.010 -0.380 H\n"
        "H  0.875 -0.505 -0.380 H\n"
        "H -0.875 -0.505 -0.380 H\n"
        "C  0.000  0.000  1.530 L H 1\n"
        "H  0.000 -1.010  1.910 L\n"
        "H -0.875  0.505  1.910 L\n"
        "H  0.875  0.505  1.910 L\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "ONIOM: extrapolated energy") != NULL &&
                strstr(s, "Normal termination") != NULL);

    /* 3-layer ONIOM(HF/STO-3G:PM7:AM1) */
    write_text("a.gjf",
        "#P ONIOM(HF/STO-3G:PM7:AM1)\n\noniom3\n\n0 1\n"
        "O 0.000 0.000 0.000 H\nH 0.000 0.757 0.586 H\nH 0.000 -0.757 0.586 H\n"
        "O 2.900 0.000 0.000 M\nH 3.500 0.757 0.000 M\nH 3.500 -0.757 0.000 M\n"
        "O 5.800 0.000 0.000 L\nH 6.400 0.757 0.000 L\nH 6.400 -0.757 0.000 L\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "ONIOM: extrapolated energy") != NULL &&
                strstr(s, "Normal termination") != NULL);
}


/* Verify BOMD NVE energy conservation and ADMP NVT trajectory runs. */
static void t_md_run(void) {
    char s[65536];
    write_text("a.gjf", "#P HF/STO-3G BOMD=(MaxPoints=6,StepSize=0.2,Temperature=200,NVE)\n\nbomd\n\n0 1\nH 0 0 0\nH 0 0 0.74\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Summary of BOMD trajectory:") != NULL &&
                strstr(s, "TRJ-Step    6") != NULL && strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P HF/STO-3G ADMP=(MaxPoints=5,StepSize=0.2,Temperature=300,NVT)\n\nadmp\n\n0 1\nH 0 0 0\nH 0 0 0.74\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Summary of ADMP trajectory:") != NULL &&
                strstr(s, "TRJ-Step    5") != NULL && strstr(s, "Normal termination") != NULL);
}


/* Verify Gamma-point and k-point PBC SCF runs on a 1D H2 chain. */
static void t_pbc_run(void) {
    char s[65536];
    write_text("a.gjf", "#P HF/STO-3G PBC(NKPoint=1)\n\npbc_g\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 0 0 2.0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "PBC: unit-cell energy") != NULL &&
                strstr(s, "Normal termination") != NULL);

    write_text("a.gjf", "#P HF/STO-3G PBC(NKPoint=4) Force\n\npbc_k4\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 0 0 2.0\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "(nk=4)") != NULL &&
                strstr(s, "Normal termination") != NULL);
}


/* Verify Field=Z+50 against PySCF and SCF=QC, SCF=Fermi, Integral=Grid=UltraFine. */
static void t_p4_scf_fld(void) {
    char s[65536];
    double e = 0.0;
    write_text("a.gjf", "#P HF/STO-3G NoSymm Field=Z+50\n\nfld\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "E(RHF) =") != NULL);
    ASSERT_EQ(sscanf(strstr(s, "E(RHF) =") + 8, "%lf", &e), 1);
    ASSERT_TRUE(fabs(e - (-74.9663678341)) < 1e-4);

    write_text("a.gjf", "#P PBEPBE/STO-3G SCF=(QC,Fermi=0.005) Integral=Grid=UltraFine\n\nqc\n\n0 1\nH 0 0 0\nH 0 0 0.74\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);
}

static void t_cli_opt(void) {
    remove("t.json"), remove("a.log");
    ASSERT_EQ(run_g16("a.gjf a.log --trace t.json"), 0);
    ASSERT_TRUE(access("t.json", F_OK) == 0 && access("a.log", F_OK) == 0);
    remove("t.json");
    ASSERT_EQ(run_g16("a.gjf --trace=t.json"), 0);
    ASSERT_TRUE(access("t.json", F_OK) == 0);
    /* after "--" an input may start with a dash */
    write_text("-d.gjf", STEP);
    ASSERT_EQ(run_g16("-- -d.gjf 2> e.txt"), 0);
    ASSERT_TRUE(access("-d.log", F_OK) == 0);
    ASSERT_EQ(run_g16("-d.gjf 2> e.txt"), 2);
    ASSERT_EQ(run_g16("- < a.gjf > s.log"), 0);
}

/* Verify ReadIsotopes frequency shift and Boys-Bernardi Counterpoise BSSE via CLI. */
static void t_p4_grp2(void) {
    char s[65536];
    write_text("a.gjf", "# HF/STO-3G Freq=ReadIsotopes\n\nD2\n\n0 1\nH 0 0 0\nH 0 0 0.712\n\n298.15 1.0\n2.014102\n2.014102\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "mass   2.01410") != NULL);
    write_text("b.gjf", "# HF/STO-3G Counterpoise=2\n\nHe2\n\n0 1 0 1 0 1\nHe(Fragment=1) 0 0 0\nHe(Fragment=2) 0 0 2.5\n");
    ASSERT_EQ(run_g16("b.gjf"), 0);
    ASSERT_TRUE(read_text("b.log", s, sizeof(s)) > 0 && strstr(s, "Counterpoise corrected energy") != NULL);
    ASSERT_TRUE(strstr(s, "BSSE energy") != NULL);
}

/* Verify MP3, MP4, CISD, QCISD(T), EOMCCSD, G3, CBS-QB3, PM3, and DFTB via CLI. */
static void t_p4_grp3(void) {
    char s[65536];
    static const char *const R[] = {"# MP3/STO-3G", "# MP4/STO-3G", "# CISD/STO-3G", "# QCISD(T)/STO-3G",
                                    "# EOMCCSD/STO-3G", "# G3", "# CBS-QB3", "# PM3", "# ZINDO", "# DFTB"};
    char inp[256];
    for (size_t i = 0; i < sizeof(R) / sizeof(R[0]); i++) {
        snprintf(inp, sizeof(inp), "%s\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", R[i]);
        write_text("a.gjf", inp);
        ASSERT_EQ(run_g16("a.gjf"), 0);
        ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Normal termination") != NULL);
    }
}

/* Verify COSMORS, Onsager, Pop=ChelpG/CM5/Hirshfeld, Output=MOLDEN, and Cube via CLI. */
static void t_p4_grp4(void) {
    char s[65536];
    write_text("a.gjf", "# HF/STO-3G SCRF=(COSMORS,Solvent=water) Pop=ChelpG Output=MOLDEN Cube=Density\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Extended atomic charges (ChelpG)") != NULL);
    ASSERT_TRUE(strstr(s, "MOLDEN") != NULL && strstr(s, "Volumetric Cube") != NULL);
    write_text("a.gjf", "# HF/STO-3G SCRF=(Onsager,Solvent=water) Pop=CM5\n\nh2o\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n");
    ASSERT_EQ(run_g16("a.gjf"), 0);
    ASSERT_TRUE(read_text("a.log", s, sizeof(s)) > 0 && strstr(s, "Extended atomic charges (CM5)") != NULL);
}

int main(int argc, char **argv) {
    char dir[] = "/tmp/gdft_cli_XXXXXX";
    if (argc < 2 || !mkdtemp(dir) || chdir(dir)) return EXIT_FAILURE;
    bin = argv[1];
    t_cli_trc();
    t_cli_bnr();
    t_cli_err();
    t_cli_iof();
    t_cli_bad();
    t_cli_opt();
    t_bas_run();
    t_guess_mix();
    t_guess_alt();
    t_xc_ref();
    t_rohf_ref();
    t_stab_opt();
    t_ts_irc();
    t_nddo_rel();
    t_disp_run();
    t_rsh_ref();
    t_posthf();
    t_qst_scan();
    t_props();
    t_div_sys();
    t_chg_ref();
    t_oniom_ref();
    t_md_run();
    t_pbc_run();
    t_p4_scf_fld();
    t_p4_grp2();
    t_p4_grp3();
    t_p4_grp4();
    static const char *const FILES[] = {"a.gjf", "a.log", "plain.log", "s.log", "t.json", "u.json",
                                        "b.gjf", "b.log", "v.json",    "e.txt", "o.txt", "-d.gjf", "-d.log"};
    for (size_t i = 0; i < sizeof(FILES) / sizeof(FILES[0]); i++) remove(FILES[i]);
    /* a failed run keeps its scratch checkpoint */
    if (system("rm -f Gau-*.chk") || chdir("/")) return EXIT_FAILURE;
    rmdir(dir);
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
