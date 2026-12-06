#include "gjf.h"
#include "iop.h"
#include "test.h"
#include <stdio.h>
#include <string.h>

#define ANG 1.8897261246257702

static gjf_job job;
static char err[256];

static int parse_text(const char *text) {
    const char *cur = text;
    return gjf_next(&cur, &job, err, sizeof(err));
}

static double atom_dist(int a, int b) {
    double r2 = 0.0;
    for (int k = 0; k < 3; k++)
        r2 += pow(job.xyz[3 * a + k] - job.xyz[3 * b + k], 2);
    return sqrt(r2) / ANG;
}

/* Verify Cartesian geometry and charge/multiplicity parsing. */
static void t_gjf_cart(void) {
    ASSERT_EQ(parse_text("%nprocshared=4\r\n%mem=1GB\r\n#p RB3LYP/def2SVP Force ! note\r\n\r\nt\r\n\r\n0,1\r\n"
                         "O,0.,0.,0.1173\r\n1 0 0.7572 -0.4692\r\nH 0 -0.7572 -0.4692\r\n\r\n"),
        1);
    ASSERT_EQ(job.nproc, 4);
    ASSERT_EQ(job.func, GJF_B3LYP);
    ASSERT_EQ(job.work, GJF_FORCE);
    ASSERT_EQ(job.natm, 3);
    ASSERT_EQ(job.z[1], 1);
    ASSERT_NEAR(job.xyz[2], 0.1173 * ANG, 1e-10);
    ASSERT_TRUE(!strcmp(job.basis, "def2svp"));
}

/* Verify route keyword normalization and option splitting. */
static void t_gjf_rte(void) {
    ASSERT_EQ(parse_text("# hf cis sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# b3lyp cis sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf 6-31g(d,p) 5d\n td = (nstates=4,\n singlets)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.work, GJF_TD);
    ASSERT_EQ(job.nstates, 4);
    ASSERT_TRUE(!strcmp(job.basis, "631gss"));
    ASSERT_EQ(job.spin, 0);
    ASSERT_EQ(parse_text("# b3lyp td=(50-50,nstates=12)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_TD && job.func == GJF_B3LYP && job.nstates == 12 && job.spin == 2);
    ASSERT_EQ(parse_text("# b3lyp td=(nstates=3,noneqsolv) scrf=(solvent=water) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_TD && job.nstates == 3 && job.solvent);
    ASSERT_EQ(parse_text("# b3lyp td=(nstates=3,eqsolv) scrf=(solvent=water) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_TD && job.td_eq);
    ASSERT_EQ(parse_text("# b3lyp td=(eqsolv,noneqsolv) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(!job.td_eq);
    ASSERT_EQ(parse_text("# b3lyp td=(conver=6,maxdiag=20,demin=3) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# b3lyp td=(conver=12) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# b3lyp td=(add=3) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# b3lyp td=(read) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# b3lyp td=(restart) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# b3lyp td=(nstates=read) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# pbepbe tda=triplets\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_TDA && job.spin == 1);
    ASSERT_EQ(parse_text("# opt td=(root=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_OPT && job.exc == 1 && job.root == 2);
    ASSERT_EQ(parse_text("# hf guess=(harris,nomix,save,always,checkpoint) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.guess_read);
    ASSERT_EQ(parse_text("# hf irc=(maxcycle=7) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.irc_maxpoints, 7);
    ASSERT_EQ(parse_text("# hf opt=saddle sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.opt_ts, 1);
    ASSERT_EQ(parse_text("# hf densityfit=(coulomb,iterative) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# hf densityfit=(overlap) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf nodensityfit sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf opt=saddle=2 sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("#\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_HF);
    ASSERT_TRUE(!strcmp(job.basis, "sto3g"));
}

/* Verify Freq, Raman, and thermochemistry option parsing. */
static void t_gjf_frq(void) {
    ASSERT_EQ(parse_text("# hf freq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.freq && job.work == GJF_SP);
    ASSERT_NEAR(job.temp, 298.15, 1e-9);
    ASSERT_NEAR(job.press, 1.0, 1e-9);
    ASSERT_EQ(parse_text("# opt freq=noraman temperature=400 pressure=2\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.freq && job.work == GJF_OPT);
    ASSERT_NEAR(job.temp, 400.0, 1e-9);
    ASSERT_NEAR(job.press, 2.0, 1e-9);
}

/* Verify Z-matrix geometry converts to expected Cartesians. */
static void t_gjf_zmat(void) {
    /* hydrogen peroxide with variables, then a dummy atom with literals */
    ASSERT_EQ(parse_text("# opt\n\nt\n\n0 1\nO1\nO2 O1 roo\nH1 O1 roh O2 aoo\nH2 O2 roh O1 aoo H1 d\n"
                         "Variables:\nroo=1.45\nroh 0.97\naoo=100.\n\nConstants:\nd=115.\n\n"),
        1);
    ASSERT_EQ(job.natm, 4);
    ASSERT_NEAR(atom_dist(0, 1), 1.45, 1e-9);
    ASSERT_NEAR(atom_dist(2, 0), 0.97, 1e-9);
    ASSERT_NEAR(atom_dist(3, 1), 0.97, 1e-9);
    const double c = cos(100.0 * 0.017453292519943295), s = sin(100.0 * 0.017453292519943295);
    const double dz = 1.45 - 2 * 0.97 * c, perp = 0.97 * s;
    const double hh = dz * dz + 2 * perp * perp * (1.0 - cos(115.0 * 0.017453292519943295));
    ASSERT_NEAR(atom_dist(2, 3), sqrt(hh), 1e-9);
    ASSERT_EQ(parse_text("#\n\nt\n\n0 1\nX\nH 1 0.5\nH 1 0.5 2 180.\n"), 1);
    ASSERT_EQ(job.natm, 2);
    ASSERT_NEAR(atom_dist(0, 1), 1.0, 1e-9);
}

/* Verify Link1 multi-step inputs separate cleanly. */
static void t_gjf_lnk(void) {
    const char *cur = "# sp\n\na\n\n0 1\nH 0 0 0\nH 0 0 .7\n\n--Link1--\n# force\n\nb\n\n0 1\nH 0 0 0\nH 0 0 .8\n\n";
    ASSERT_EQ(gjf_next(&cur, &job, err, sizeof(err)), 1);
    ASSERT_EQ(job.work, GJF_SP);
    ASSERT_EQ(gjf_next(&cur, &job, err, sizeof(err)), 1);
    ASSERT_EQ(job.work, GJF_FORCE);
    ASSERT_EQ(gjf_next(&cur, &job, err, sizeof(err)), 0);
}

/* Verify CRLF, BOM, and tab-delimited inputs parse. */
static void t_gjf_crlf(void) {
    ASSERT_EQ(parse_text("\xEF\xBB\xBF%CPU=0-3\n%NoSave\n#P Opt=(CalcFC,MaxCycle=200) B3LYP/def2SVP SCF=(XQC,Tight)\n"
                         "# Int=UltraFine Pop\n\nt\n\n0 1\n h(Fragment=1) 0 0 0\n H(Fragment=1) 0 0 .74\n"),
        1);
    ASSERT_EQ(job.nproc, 4);
    ASSERT_EQ(job.work, GJF_OPT);
    ASSERT_EQ(job.tight, 1);
    ASSERT_EQ(job.natm, 2);
    ASSERT_EQ(job.opt_maxit, 200);
    ASSERT_EQ(job.level, GJF_VERBOSE);
    ASSERT_EQ(parse_text("# hf sto-3g\n\nt\n\n0 1\nH(Iso=2) 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.iso_mass[0], 2.0, 1e-12);
    ASSERT_EQ(parse_text("# hf sto-3g\n\nt\n\n0 1\nH(BadParam=2) 0 0 0\nH 0 0 .74\n"), -1);
}

/* Verify Opt=Restart and Geom=Check/AllCheck parsing. */
static void t_gjf_rst(void) {
    ASSERT_EQ(parse_text("%chk=dir.v2/run\n%oldchk=prev.chk\n#T opt=(restart,maxcycle=7) hf/sto-3g scf=(maxcycle=99)\n\n"),
        1);
    ASSERT_TRUE(!strcmp(job.chk, "dir.v2/run.chk") && !strcmp(job.oldchk, "prev.chk"));
    ASSERT_EQ(job.opt_restart, 1);
    ASSERT_EQ(job.geom, GJF_GEOM_ALL);
    ASSERT_EQ(job.opt_maxit, 7);
    ASSERT_EQ(job.scf_maxit, 99);
    ASSERT_EQ(job.level, GJF_TERSE);
    ASSERT_EQ(job.natm, 0);
    ASSERT_EQ(parse_text("# hf geom=(checkpoint,connectivity) guess=read\n\nt\n\n1 1\n\n"), 1);
    ASSERT_EQ(job.geom, GJF_GEOM_CHECK);
    ASSERT_EQ(job.guess_read, 1);
    ASSERT_EQ(job.charge, 1);
    ASSERT_EQ(job.level, GJF_NORMAL);
    ASSERT_EQ(parse_text("# hf guess(read)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n"), 1);
    ASSERT_EQ(job.guess_read, 1);
    ASSERT_EQ(job.natm, 2);
    ASSERT_EQ(parse_text("# hf opt=(maxstep=10) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(fabs(job.opt_maxstep - 0.1) < 1e-12);
    ASSERT_EQ(parse_text("# hf opt=(maxstep=0) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
}

/* Verify Gen basis section parsing after molecule block. */
static void t_gjf_gen(void) {
    ASSERT_EQ(parse_text("# hf/gen geom=connectivity\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n1 2 1.0\n2\n\n"
                         "H 0\nSTO-3G\n****\n\n"),
        1);
    ASSERT_TRUE(!strcmp(job.basis, "gen") && job.gen && !strncmp(job.gen, "H 0\n", 4));
    ASSERT_EQ(parse_text("# hf/gen\n\nzm\n\n0 1\nH\nH 1 r\n\nr=0.74\n\nH 0\nSTO-3G\n****\n\n"), 1);
    ASSERT_TRUE(job.gen && !strncmp(job.gen, "H 0\n", 4));
    ASSERT_EQ(parse_text("# hf/gen\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n"), -1);
    ASSERT_TRUE(!strcmp(gjf_basis_key("6-31G**"), "631gss") && !strcmp(gjf_basis_key("cc-pvdz"), "ccpvdz") && !gjf_basis_key("not-a-basis"));
}

/* Verify GenECP effective core potential section parsing. */
static void t_gjf_ecp(void) {
    ASSERT_EQ(parse_text("# hf/genecp\n\nt\n\n0 1\nBr 0 0 0\nH 0 0 1.4\n\nBr H 0\nSTO-3G\n****\n\nBr 0\nX 0 28\nl\n1\n"
                         "1 1.0 1.0\n\n"),
        1);
    ASSERT_TRUE(!strcmp(job.basis, "gen") && !strcmp(job.label, "GenECP") && job.pseudo);
    ASSERT_TRUE(job.ecp && !strncmp(job.ecp, "Br 0\nX", 6));
    ASSERT_EQ(parse_text("# hf/gen pseudo=read\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\nH 0\n"), 1);
    ASSERT_TRUE(job.pseudo && job.ecp != NULL);
    ASSERT_EQ(parse_text("# hf/genecp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n"), -1);
    ASSERT_EQ(parse_text("# hf/def2svp pseudo=read\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n"), -1);
}

/* Verify method/functional enum mapping from route tokens. */
static void t_gjf_fn(void) {
    static const char *const ROUTE[] = { "# hf/6-31g**", "# hf/6-31g** 5d", "# hf/sto-3g 6d", "# hf/def2svp", "# hf/gen" };
    static const int CARTD[] = { 1, 0, 1, 0, 0 };
    for (int i = 0; i < 5; i++) {
        char text[128];
        snprintf(text, sizeof(text), "%s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n", ROUTE[i]);
        ASSERT_EQ(parse_text(text), 1);
        ASSERT_EQ(job.cartd, CARTD[i]);
    }
}

/* an open shell is unrestricted without a prefix, and U asks for it in a singlet */
static void t_gjf_spn(void) {
    static const char *const ROUTE[] = { "# hf", "# uhf", "# rhf", "# ub3lyp", "# b3lyp" };
    static const int MULT[] = { 1, 1, 1, 1, 3 }, UNRES[] = { 0, 1, 0, 1, 1 };
    for (int i = 0; i < 5; i++) {
        char text[128];
        snprintf(text, sizeof(text), "%s\n\nt\n\n0 %d\nH 0 0 0\nH 0 0 .74\n\n", ROUTE[i], MULT[i]);
        ASSERT_EQ(parse_text(text), 1);
        ASSERT_EQ(job.unres, UNRES[i]);
    }
}

/* Verify SCRF PCM/CPCM/SMD and solvent name parsing. */
static void t_gjf_slv(void) {
    static const char *const ROUTE[] = { "# hf scrf", "# hf SCRF=CPCM", "# hf scrf=(iefpcm,solvent=Acetonitrile)",
        "# hf scrf=(solvent=n,n-DiMethylFormamide,cpcm)", "# hf scrf=smd", "# b3lyp/sdd", "# hf/lanl2dz", "# b3lyp/6-311+g(d,p)", "# b3lyp/def2-tzvp", "# hf/cc-pvdz" };
    static const char *const NAME[] = { "water", "water", "acetonitrile", "n,n-dimethylformamide" };
    static const int CPCM[] = { 0, 1, 0, 1 };
    for (int i = 0; i < 4; i++) {
        char text[160];
        snprintf(text, sizeof(text), "%s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n", ROUTE[i]);
        ASSERT_EQ(parse_text(text), 1);
        ASSERT_TRUE(job.solvent == gjf_solvent_find(NAME[i]));
        ASSERT_EQ(job.cpcm, CPCM[i]);
    }
    ASSERT_TRUE(gjf_solvent_find("Cyclo Hexane") == gjf_solvent_find("cyclohexane"));
    ASSERT_EQ(parse_text("# hf\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n"), 1);
    ASSERT_TRUE(!job.solvent);
}

/* Verify Guess=Mix, Guess=Alter pair parsing, and def2-SVP alias resolution. */
static void t_gjf_mix(void) {
    ASSERT_EQ(parse_text("# hf guess=mix sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.0\n"), 1);
    ASSERT_TRUE(job.guess_mix && job.unres);
    ASSERT_EQ(parse_text("# rhf/sto-3g guess=alter\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n1 2\n\n"), 1);
    ASSERT_TRUE(job.guess_alter && job.n_alter == 1);
    ASSERT_TRUE(job.alter[0][0] == 0 && job.alter[0][1] == 0 && job.alter[0][2] == 1);
    ASSERT_EQ(parse_text("# uhf/sto-3g guess=alter\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n1 2\n\n1 2\n\n"), 1);
    ASSERT_TRUE(job.guess_alter && job.n_alter == 2 && job.alter[1][0] == 1);
    ASSERT_EQ(parse_text("# hf/def2-svp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(!strcmp(job.basis, "def2svp"));
}

/* Verify route parsing of GGA, global hybrid, and meta-GGA functionals. */
static void t_gjf_xc(void) {
    static const char *const NAME[] = { "BLYP", "BP86", "OLYP", "PW91PW91", "B3PW91", "B3P86",
        "O3LYP", "BHandHLYP", "TPSS", "SCAN", "M06L", "TPSSh", "M06", "M06-2X" };
    static const gjf_func ID[] = { GJF_BLYP, GJF_BP86, GJF_OLYP, GJF_PW91, GJF_B3PW91, GJF_B3P86,
        GJF_O3LYP, GJF_BHANDHLYP, GJF_TPSS, GJF_SCAN, GJF_M06L, GJF_TPSSH, GJF_M06, GJF_M062X };
    for (size_t i = 0; i < sizeof(NAME) / sizeof(NAME[0]); i++) {
        char buf[128];
        snprintf(buf, sizeof(buf), "# %s/def2-svp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", NAME[i]);
        ASSERT_EQ(parse_text(buf), 1);
        ASSERT_EQ(job.func, ID[i]);
    }
}

/* Verify RO-prefixed HF and DFT method parsing for open-shell systems. */
static void t_gjf_ro(void) {
    ASSERT_EQ(parse_text("# rohf/def2-svp\n\nt\n\n1 2\nO 0 0 0\nH 0 0 1\nH 0 1 0\n"), 1);
    ASSERT_TRUE(job.rohf && !job.unres && job.func == GJF_HF);
    ASSERT_EQ(parse_text("# rob3lyp/sto-3g\n\nt\n\n0 3\nO 0 0 0\nO 0 0 1.2\n"), 1);
    ASSERT_TRUE(job.rohf && !job.unres && job.func == GJF_B3LYP);
}

/* Verify Polar route keyword parsing. */
static void t_gjf_pol(void) {
    ASSERT_EQ(parse_text("# hf/sto-3g polar\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_POLAR);
    ASSERT_EQ(parse_text("# hf/sto-3g polar=optrot\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf/sto-3g opt polar\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf/sto-3g td polar\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
}

/* Verify Stable and Stable=Opt route keyword parsing. */
static void t_gjf_stb(void) {
    ASSERT_EQ(parse_text("# rhf/sto-3g stable\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.5\n"), 1);
    ASSERT_TRUE(job.work == GJF_STAB && !job.stab_opt);
    ASSERT_EQ(parse_text("# rhf/sto-3g stable=opt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 2.5\n"), 1);
    ASSERT_TRUE(job.work == GJF_STAB && job.stab_opt);
}

/* Verify Opt=(TS,CalcFC) and IRC option parsing (direction, maxpoints, stepsize). */
static void t_gjf_ts(void) {
    ASSERT_EQ(parse_text("# hf/sto-3g opt=(ts,calcfc)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_OPT && job.opt_ts && job.opt_calcfc == 1);
    ASSERT_EQ(parse_text("# hf/sto-3g irc=(forward,maxpoints=6,stepsize=12)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.work == GJF_IRC && job.irc_dir == 1 && job.irc_maxpoints == 6);
    ASSERT_NEAR(job.irc_stepsize, 0.12, 1e-9);
}

/* Verify NDDO semiempirical methods and Integral=X2C/DKH2 parsing. Only PM7 is parameterized
 * (single PM7 table in nddo_tbl.h); the rest would silently run PM7 numbers, so they fail loud. */
static void t_gjf_rel(void) {
    ASSERT_EQ(parse_text("# PM7\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_PM7);
    static const char *const REJ[] = { "PM6", "AM1", "MNDO", "UPM6", "ROMNDO" };
    for (size_t i = 0; i < sizeof(REJ) / sizeof(REJ[0]); i++) {
        char buf[128];
        snprintf(buf, sizeof(buf), "# %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", REJ[i]);
        ASSERT_EQ(parse_text(buf), -1);
        ASSERT_TRUE(strstr(err, "unsupported NDDO method") != NULL);
        ASSERT_TRUE(strstr(err, "only PM7 is parameterized") != NULL);
    }
    ASSERT_EQ(parse_text("# hf/def2-svp integral=x2c\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.rel, 1);
    ASSERT_EQ(parse_text("# hf/def2-svp integral=dkh2\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.rel, 2);
}

/* Verify EmpiricalDispersion=GD3/GD3BJ and standalone GD3/GD3BJ route parsing. */
static void t_gjf_dsp(void) {
    ASSERT_EQ(parse_text("# b3lyp/def2-svp empiricaldispersion=gd3\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.disp, 1);
    ASSERT_EQ(parse_text("# pbe/def2-svp empiricaldispersion=gd3bj\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.disp, 2);
    ASSERT_EQ(parse_text("# b3lyp/sto-3g gd3bj\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.disp, 2);
}

/* Verify CAM-B3LYP and wB97XD route keyword parsing. */
static void t_gjf_rsh(void) {
    ASSERT_EQ(parse_text("# cam-b3lyp/def2-svp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_CAM_B3LYP);
    ASSERT_EQ(parse_text("# wb97xd/def2-svp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_WB97XD);
}

/* Verify Post-HF and double-hybrid route keywords parse correctly. */
static void t_gjf_phf(void) {
    ASSERT_EQ(parse_text("# MP2/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_MP2);
    ASSERT_EQ(parse_text("# CCSD/6-31G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_CCSD);
    ASSERT_EQ(parse_text("# CCSD(T)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_CCSDT);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/6-31G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_CASSCF);
    ASSERT_EQ(job.cas_elec, 2);
    ASSERT_EQ(job.cas_orb, 2);
    ASSERT_EQ(parse_text("# MRCI/STO-3G\n\nt\n\n0 1\nLi 0 0 0\nH 0 0 1.6\n"), 1);
    ASSERT_EQ(job.func, GJF_MRCI);
    ASSERT_EQ(parse_text("# B2PLYP/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_B2PLYP);
}

/* Verify Opt=QST2, Opt=QST3, Scan, and Opt=ModRedundant parsing. */
static void t_gjf_qst(void) {
    ASSERT_EQ(parse_text(
                  "# HF/STO-3G Opt=QST2\n\nr\n\n0 1\nH 0 0 0\nH 0 0 0.7\n\np\n\n0 1\nH 0 0 0\nH 0 0 1.4\n"),
        1);
    ASSERT_EQ(job.opt_ts, 2);
    ASSERT_EQ(parse_text(
                  "# HF/STO-3G Opt=QST3\n\nr\n\n0 1\nH 0 0 0\nH 0 0 0.7\n\np\n\n0 1\nH 0 0 0\nH 0 0 1.4\n\nts\n\n0 1\nH 0 0 0\nH 0 0 1.0\n"),
        1);
    ASSERT_EQ(job.opt_ts, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G Scan\n\ns\n\n0 1\nH 0 0 0\nH 0 0 0.7\n\nB 1 2 S 3 0.1\n"), 1);
    ASSERT_EQ(job.work, GJF_SCAN_JOB);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'B');
    ASSERT_EQ(job.mods[0].nsteps, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant\n\nm\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nB 1 2 S 2 0.05\n"), 1);
    ASSERT_EQ(job.work, GJF_OPT);
    ASSERT_EQ(job.scan_mode, 2);
    ASSERT_EQ(job.nmods, 1);
}

/* Verify NMR, EPR, Freq=VCD, Freq=ROA, and Pop=NBO route parsing. */
static void t_gjf_prp(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G NMR=GIAO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.prop_flags, 1);
    ASSERT_EQ(parse_text("# UHF/STO-3G EPR\n\nt\n\n0 2\nH 0 0 0\n"), 1);
    ASSERT_EQ(job.prop_flags, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=VCD\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "VCD/ROA") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=ROA\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "VCD/ROA") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G Pop=NBO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.prop_flags, 16);
    /* NMR selective masking: staged 0-based indices; the engine stays all-atom (nmr.c fills
     * nmr_iso/aniso[512] and the selection is an output filter), so masked-all stages the full set. */
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=(1,2))\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.prop_flags & 1, 1);
    ASSERT_EQ(job.nmr_sel, 1);
    ASSERT_EQ(job.nmr_nsel, 2);
    ASSERT_EQ(job.nmr_sel_idx[0], 0);
    ASSERT_EQ(job.nmr_sel_idx[1], 1);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR=GIAO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nmr_sel, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nmr_sel, 1);
    ASSERT_EQ(job.nmr_nsel, 1);
    ASSERT_EQ(job.nmr_sel_idx[0], 1);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,NotAtoms=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nmr_sel, 2);
    ASSERT_EQ(job.nmr_nsel, 1);
    ASSERT_EQ(job.nmr_sel_idx[0], 0);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=1-2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nmr_nsel, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant NMR=GIAO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nB 1 2\nAtoms=2\n"), 1);
    ASSERT_EQ(job.nmr_sel, 1);
    ASSERT_EQ(job.nmr_nsel, 1);
    ASSERT_EQ(job.nmr_sel_idx[0], 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nAtoms=1\n"), -1);
    ASSERT_TRUE(strstr(err, "not supported") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "needs") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "needs") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(Atoms=1,NotAtoms=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "takes one") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(Atoms=1,Atoms=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "takes one") != NULL);
    /* Consumer-side inline range check at job init: the route caps inline lists at 512, so an inline
     * list past natm parses but must fail loud at setup. Section lines are already range-checked by
     * gjf.c, and valid lists pass the init check untouched. */
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=(1,2))\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(gjf_nmr_check(&job, err, sizeof(err)), 0);
    ASSERT_EQ(job.nmr_sel, 1);
    ASSERT_EQ(job.nmr_nsel, 2);
    ASSERT_EQ(job.nmr_sel_idx[0], 0);
    ASSERT_EQ(job.nmr_sel_idx[1], 1);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,Atoms=(1,5))\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(gjf_nmr_check(&job, err, sizeof(err)), -1);
    ASSERT_TRUE(strstr(err, "needs") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G NMR(GIAO,NotAtoms=1-3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(gjf_nmr_check(&job, err, sizeof(err)), -1);
    ASSERT_TRUE(strstr(err, "needs") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant NMR=GIAO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nB 1 2\nAtoms=5\n"), -1);
    ASSERT_TRUE(strstr(err, "needs") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant NMR=GIAO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nB 1 2\nAtoms=2\n"), 1);
    ASSERT_EQ(gjf_nmr_check(&job, err, sizeof(err)), 0);
    ASSERT_EQ(job.nmr_sel, 1);
    ASSERT_EQ(job.nmr_nsel, 1);
    ASSERT_EQ(job.nmr_sel_idx[0], 1);
}

/* Verify malformed or unsupported GJF inputs fail cleanly. */

/* Verify external point-charge route keyword and x y z q block parsing. */
static void t_gjf_chg(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Charge\n\nt\n\n0 1\nO 0 0 0\nH 0 0.757 0.586\nH 0 -0.757 0.586\n\n2.0 0.0 0.0 0.5\n-2.0 1.0 0.0 -0.5\n"), 1);
    ASSERT_EQ(job.nchg, 2);
    ASSERT_TRUE(fabs(job.chg_q[0] - 0.5) < 1e-12);
    ASSERT_TRUE(fabs(job.chg_q[1] - (-0.5)) < 1e-12);
}

/* Verify 2-layer and 3-layer ONIOM route and geometry layer/link-atom parsing. */
static void t_gjf_oniom(void) {
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM7)=EmbedCharge\n\nt\n\n0 1\nO 0 0 0 H\nH 0 0.757 0.586 H\nH 0 -0.757 0.586 L H 1\n"), 1);
    ASSERT_EQ(job.oniom_layers, 2);
    ASSERT_EQ(job.oniom_embed, 1);
    ASSERT_EQ(job.oniom_func[0], GJF_HF);
    ASSERT_EQ(job.oniom_func[1], GJF_PM7);
    ASSERT_EQ(job.oniom_layer[0], 0);
    ASSERT_EQ(job.oniom_layer[2], 1);
    ASSERT_EQ(job.oniom_link_host[2], 0);
    ASSERT_EQ(parse_text("# ONIOM(B3LYP/6-31G:HF/STO-3G:PM7)\n\nt\n\n0 1\nC 0 0 0 H\nC 1.5 0 0 M H 1\nC 3.0 0 0 L H 2\n"), 1);
    ASSERT_EQ(job.oniom_layers, 3);
    ASSERT_EQ(job.oniom_layer[1], 1);
    ASSERT_EQ(job.oniom_layer[2], 2);
    /* Unparameterized NDDO layers would silently run PM7 numbers, so they fail loud. */
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM6)\n\nt\n\n0 1\nO 0 0 0 H\nH 0 0.757 0.586 H\nH 0 -0.757 0.586 L H 1\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported NDDO layer method") != NULL);
    ASSERT_TRUE(strstr(err, "only PM7 is parameterized") != NULL);
}

/* Verify BOMD and ADMP route options and ReadVelocity block parsing. */
static void t_gjf_md(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G BOMD=(MaxPoints=10,StepSize=0.5,Temperature=300,NVE)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), 1);
    ASSERT_EQ(job.work, GJF_BOMD);
    ASSERT_EQ(job.md_maxpt, 10);
    ASSERT_TRUE(fabs(job.md_step - 0.5) < 1e-12);
    ASSERT_TRUE(fabs(job.md_temp - 300.0) < 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G ADMP=(MaxPoints=5,StepSize=0.2,NVT)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), 1);
    ASSERT_EQ(job.work, GJF_ADMP);
    ASSERT_EQ(job.md_nvt, 1);
}

/* Verify PBC route option and Tv lattice translation vector parsing. */
static void t_gjf_pbc(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NKPoint=4)\n\npbc\n\n0 1\nH 0 0 0\nH 0 0 0.74\nTv 0 0 2.0\n"), 1);
    ASSERT_EQ(job.n_tv, 1);
    ASSERT_EQ(job.pbc_nk, 4);
    ASSERT_EQ(job.natm, 2);
}

/* Verify SCF=QC/XQC/Fermi, Integral=Grid, %OldChk/%Rwf, and Field route parsing. */
static void t_gjf_p4a(void) {
    ASSERT_EQ(parse_text("%OldChk=old.chk\n%Rwf=my.rwf\n# HF/STO-3G SCF=(QC,Fermi=0.01) Integral=Grid=UltraFine Field=Z+50\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), 1);
    ASSERT_EQ(job.scf_qc, 2);
    ASSERT_TRUE(fabs(job.scf_fermi - 0.01) < 1e-12);
    ASSERT_EQ(job.grid_lvl, 3);
    ASSERT_TRUE(fabs(job.efield[2] - 0.005) < 1e-12);
    ASSERT_EQ(strcmp(job.oldchk, "old.chk"), 0);
    ASSERT_EQ(parse_text("# hf scf=(xqc,maxconventional=12,ndamp=4,maxnr=5,pseudodiagonalization=30,vshift=100,tightintegrals,nofinaliteration,incfock,big,pdiag,sd,dm,pass,tightlineq,vtl,incore,conventional,varacc,novarint,fsymm,intrep,save,nosymm,noidsymm,nodsymm) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.scf_qc, 1);
    ASSERT_EQ(job.nosymm, 1);
    ASSERT_EQ(parse_text("# hf scf=(conver=4) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(fabs(job.scf_conv - 1e-4) < 1e-12 && !job.tight);
    ASSERT_EQ(parse_text("# hf nosymm sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nosymm, 1);
    ASSERT_EQ(parse_text("# hf scf=(symm) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# hf scf=(idsymm) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf scf=(dsymm) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf scf=(conver=8) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.tight);
}

/* Verify ReadIsotopes, Anharmonic, FCHT, Conical, Counterpoise, Fragment, and External parsing, and NAC rejection. */
static void t_gjf_p4b(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(ReadIsotopes,Anharmonic,FCHT) Counterpoise=2\n\nt\n\n0 1 0 1 0 1\nH(Fragment=1) 0 0 0\nH(Fragment=2) 0 0 0.74\n\n298.15 1.0\n2.014\n1.008\n"), 1);
    ASSERT_EQ(job.freq_isotopes, 1);
    ASSERT_EQ(job.freq_anharm, 1);
    ASSERT_EQ(job.freq_fc, 2);
    ASSERT_EQ(job.counterpoise, 2);
    ASSERT_EQ(job.frag_idx[0], 1);
    ASSERT_EQ(job.frag_idx[1], 2);
    ASSERT_TRUE(fabs(job.iso_mass[0] - 2.014) < 1e-6);
    ASSERT_EQ(parse_text("# HF/STO-3G NAC\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), -1);
    ASSERT_TRUE(strstr(err, "nonadiabatic coupling") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=Conical External=myext.sh\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), 1);
    ASSERT_EQ(job.opt_conical, 1);
    ASSERT_EQ(strcmp(job.external_cmd, "myext.sh"), 0);
}

/* Verify MP3, MP4, CISD, QCISD(T), EOMCCSD, SAC-CI, G3, G4, CBS-QB3, W1U parsing.
 * PM3/ZINDO/INDO/CNDO/DFTB have no parameterization of their own (single PM7 table),
 * so they fail loud instead of silently running PM7 numbers. */
static void t_gjf_p4c(void) {
    static const char *const M[] = { "MP3/STO-3G", "MP4/STO-3G", "MP4(SDQ)/STO-3G", "CISD/STO-3G", "QCISD/STO-3G",
        "QCISD(T)/STO-3G", "EOMCCSD/STO-3G", "SAC-CI/STO-3G", "G3", "G4", "CBS-QB3", "W1U" };
    char buf[128];
    for (size_t i = 0; i < sizeof(M) / sizeof(M[0]); i++) {
        snprintf(buf, sizeof(buf), "# %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", M[i]);
        ASSERT_EQ(parse_text(buf), 1);
    }
    static const char *const REJNDDO[] = { "PM3", "ZINDO", "INDO", "CNDO", "DFTB", "SCC-DFTB" };
    for (size_t i = 0; i < sizeof(REJNDDO) / sizeof(REJNDDO[0]); i++) {
        snprintf(buf, sizeof(buf), "# %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n", REJNDDO[i]);
        ASSERT_EQ(parse_text(buf), -1);
        ASSERT_TRUE(strstr(err, "unsupported NDDO method") != NULL);
        ASSERT_TRUE(strstr(err, "only PM7 is parameterized") != NULL);
    }
    ASSERT_EQ(parse_text("# ZINDO\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported NDDO method ZINDO") != NULL);
    ASSERT_TRUE(strstr(err, "ZINDO/S excited states are not run here") != NULL);
}

/* Verify SCRF modes, Pop=ChelpG/MK/Hirshfeld/CM5/AIM, Output=WFN/WFX/MOLDEN, and Cube/Density parsing. */
static void t_gjf_p4d(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF=(COSMORS,Solvent=water) Pop=(ChelpG,CM5) Output=MOLDEN Cube=Density\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0.74\n"), 1);
    ASSERT_EQ(job.scrf_mode, 5);
    ASSERT_TRUE((job.prop_flags & (32 | 256)) == (32 | 256));
    ASSERT_EQ(job.out_wfn, 3);
    ASSERT_EQ(job.cube_kind, 1);
}

/* Verify IOp overlay parsing and custom-DFT resolution. */
static void t_gjf_iop(void) {
    ASSERT_EQ(parse_text("# iop(3/76=0586104139,3/78=0765607656) blyp sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.iop_custom);
    ASSERT_EQ(job.func, GJF_BLYP);
    ASSERT_NEAR(job.iop_hfx, 0.4139, 1e-12);
    ASSERT_NEAR(job.iop_dfx[0], 0.5861, 1e-12);
    ASSERT_NEAR(job.iop_dfx[1], 0.5861, 1e-12);
    ASSERT_NEAR(job.iop_dfx[2], 0.7656, 1e-12);
    ASSERT_NEAR(job.iop_dfx[3], 0.7656, 1e-12);
    ASSERT_EQ(parse_text("# blyp iop(3/76=0538504615) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.iop_custom);
    ASSERT_NEAR(job.iop_hfx, 0.4615, 1e-12);
    ASSERT_NEAR(job.iop_dfx[2], 1.0, 1e-12);
    /* PM6 has no parameterization of its own (single PM7 table), so it fails loud; the overlay-1
     * IOp coverage (opt_conv + iop1152) moves to PM7, which is method-independent. */
    ASSERT_EQ(parse_text("# pm6 iop(1/7=12000,1/152=1000) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported NDDO method PM6") != NULL);
    ASSERT_TRUE(strstr(err, "only PM7 is parameterized") != NULL);
    ASSERT_EQ(parse_text("# pm7 iop(1/7=12000,1/152=1000) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.opt_conv, 0.012, 1e-12);
    int v1152 = 0;
    ASSERT_TRUE(gjf_iop_find(&job, 1, 152, &v1152));
    ASSERT_EQ(v1152, 1000);
    ASSERT_EQ(parse_text("# td=(ivoguess,goccst=2,goccend=5,gdemin=1000) hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# cis=(noivoguess,hfivoguess) hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# td=(add=2) hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# td=read hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# td=restart hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# td=(nac) hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "nonadiabatic coupling") != NULL);
    ASSERT_EQ(parse_text("# cis=(sos) hf sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    /* Custom B3LYP built purely via BLYP + IOp(3/76, 3/77, 3/78) */
    ASSERT_EQ(parse_text("# blyp/sto-3g iop(3/76=1000002000,3/77=0720008000,3/78=0810010000)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.iop_custom);
    ASSERT_NEAR(job.iop_hfx, 0.20, 1e-12);
    ASSERT_NEAR(job.iop_dfx[0], 0.80, 1e-12);
    ASSERT_NEAR(job.iop_dfx[1], 0.72, 1e-12);
    ASSERT_NEAR(job.iop_dfx[2], 1.00, 1e-12);
    ASSERT_NEAR(job.iop_dfx[3], 0.81, 1e-12);
    /* Custom double-hybrid B2PLYP via IOp(3/76, 3/78, 3/131) */
    ASSERT_EQ(parse_text("# blyp/sto-3g iop(3/76=0470005300,3/78=0730007300,3/131=2700)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.iop_custom);
    ASSERT_NEAR(job.iop_hfx, 0.53, 1e-12);
    ASSERT_NEAR(job.iop_pt2, 0.27, 1e-12);
    /* B3LYP and PBE base remixes */
    ASSERT_EQ(parse_text("# b3lyp iop(3/76=0586104139) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_TRUE(job.iop_custom);
    ASSERT_NEAR(job.iop_hfx, 0.4139, 1e-12);
    /* Overlays 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 99 comprehensive coverage */
    ASSERT_EQ(parse_text("# blyp/sto-3g opt iop(1/6=40,1/7=-1,1/8=15,1/9=2,1/10=4,1/11=1,1/18=1,1/20=5,1/29=12,1/38=1) "
                         "iop(2/9=1,2/12=3,2/15=3,2/16=1,2/17=1,2/18=1,2/40=1) "
                         "iop(3/6=2,3/25=12,3/32=2,3/75=3,3/93=1,3/124=4,3/174=1000000,3/175=787500)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.opt_maxit, 40);
    ASSERT_NEAR(job.opt_conv, 1.0 / 600.0, 1e-12);
    ASSERT_NEAR(job.opt_maxstep, 0.15, 1e-12);
    ASSERT_EQ(job.opt_hess_upd, 2);
    ASSERT_EQ(job.opt_calcfc, 1);
    ASSERT_EQ(job.opt_cart, 1);
    ASSERT_EQ(job.opt_ts, 1);
    ASSERT_NEAR(job.irc_stepsize, 0.05, 1e-12);
    ASSERT_EQ(job.irc_maxpoints, 12);
    ASSERT_EQ(job.opt_noeigentest, 1);
    ASSERT_EQ(job.nosymm, 1);
    ASSERT_EQ(job.cartd, 1);
    ASSERT_NEAR(job.int_acc2e, 1e-12, 1e-18);
    ASSERT_EQ(job.grid_lvl, 3);
    ASSERT_EQ(job.rel, 1);
    ASSERT_EQ(job.disp, 2);
    ASSERT_NEAR(job.disp_s6, 1.0, 1e-12);
    ASSERT_NEAR(job.disp_s8, 0.7875, 1e-12);
    ASSERT_EQ(parse_text("# uhf/sto-3g iop(4/5=2,4/6=1,4/35=300)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.guess_mode, 2);
    ASSERT_EQ(job.guess_mix, 1);
    ASSERT_NEAR(job.scf_fermi, 300.0, 1e-12);
    ASSERT_EQ(parse_text("# hf/sto-3g td iop(4/5=2,4/35=300) "
                         "iop(5/6=8,5/7=90,5/8=2,5/13=1,5/14=200,5/22=1,5/32=10,5/38=1,5/87=400) "
                         "iop(6/7=3,6/28=2,6/72=1,6/79=3,6/80=1) "
                         "iop(7/10=350,7/11=2,7/12=9614,7/25=7,7/27=55,7/33=-1,7/40=1,7/116=1) "
                         "iop(8/6=1,8/10=1) "
                         "iop(9/6=50,9/7=7,9/28=5,9/40=4,9/41=2,9/42=6,9/44=1,9/73=1) "
                         "iop(10/6=8,10/7=70,10/18=1,10/46=1) iop(11/42=11) iop(99/5=0,99/9=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.guess_mode, 2);
    ASSERT_NEAR(job.scf_conv, 1e-8, 1e-14);
    ASSERT_EQ(job.scf_maxit, 90);
    ASSERT_EQ(job.scf_qc, 1);
    ASSERT_EQ(job.scf_noconv, 1);
    ASSERT_NEAR(job.scf_vshift, 0.2, 1e-12);
    ASSERT_EQ(job.scf_diis_mode, 1);
    ASSERT_EQ(job.scf_diis_max, 10);
    ASSERT_NEAR(job.scf_fermi, 400.0, 1e-12);
    ASSERT_EQ(job.pop_level, 2);
    ASSERT_EQ(job.pop_mo, 1);
    ASSERT_EQ(job.out_wfn, 3);
    ASSERT_NEAR(job.temp, 350.0, 1e-12);
    ASSERT_NEAR(job.press, 2.0, 1e-12);
    ASSERT_NEAR(job.freq_scale, 0.9614, 1e-12);
    ASSERT_EQ(job.freq_noprint_fc, 1);
    ASSERT_EQ(job.freq_hpmodes, 1);
    ASSERT_EQ(job.full, 1);
    ASSERT_EQ(job.nstates, 5);
    ASSERT_NEAR(job.td_print_cut, 1e-4, 1e-12);
    ASSERT_EQ(job.root, 2);
    ASSERT_NEAR(job.td_conv, 1e-6, 1e-12);
    ASSERT_EQ(job.td_maxit, 50);
    ASSERT_EQ(job.spin, 1);
    ASSERT_EQ(job.exc, 2);
    ASSERT_NEAR(job.cphf_conv, 1e-8, 1e-14);
    ASSERT_EQ(job.cphf_maxit, 70);
    ASSERT_EQ(job.cpcm, 1);
    ASSERT_TRUE((job.prop_flags & 1) != 0);
    ASSERT_EQ(job.no_archive, 1);
    /* Dual short-range + long-range HF exchange via IOp(3/107, 3/119) */
    ASSERT_EQ(parse_text("# blyp/sto-3g iop(3/107=0330000000,3/119=0650001900)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.iop_omega, 0.33, 1e-12);
    ASSERT_NEAR(job.iop_sr_hfx, 0.19, 1e-12);
    ASSERT_NEAR(job.iop_lr_hfx, 0.65, 1e-12);
    /* Malformed, unknown, and explicitly unimplemented physics IOps fail loud */
    ASSERT_EQ(parse_text("# blyp iop(3/76foo=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# blyp iop(3foo/76=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# blyp iop(2/3=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf iop(1/40=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf iop(7/41=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf iop(11/43=1) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# hf iop(3/76=0500005000) sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# blyp iop sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
}

/* Verify generalized internal coordinates: bare paths, sections, rejects. */
static void t_gjf_gic(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=GIC\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.gic, 1);
    ASSERT_EQ(job.scan_mode, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G Geom=GIC Opt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.gic, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=GICOld\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.gic, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Geom=AddGIC Opt\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nA(2,1,3) Freeze\n"), 1);
    ASSERT_EQ(job.gic, 2);
    ASSERT_EQ(job.scan_mode, 2);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'A');
    ASSERT_EQ(parse_text("# HF/STO-3G Geom=(Checkpoint,AddGIC) Opt\n\nt\n\n0 1\n\nUnFreezeAll\n"), 1);
    ASSERT_EQ(job.gic, 2);
    ASSERT_EQ(job.scan_mode, 2);
    ASSERT_EQ(job.nmods, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\n"
                         "HOH(freeze)=A(2,1,3)\nBond2=R[1,3]\nR(1,2) S 2 0.05\nUnFreezeAll\n"),
        1);
    ASSERT_EQ(job.gic, 2);
    ASSERT_EQ(job.scan_mode, 2);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'B');
    ASSERT_EQ(job.mods[0].nsteps, 2);
    ASSERT_NEAR(job.mods[0].step, 0.05 * 1.8897261246257702, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(ModRedundant,GIC)\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\n"
                         "D(2,1,3,2)\n"),
        1);
    ASSERT_EQ(job.gic, 2);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'D');
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ReadAllGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nR(1,2)\n"), 1);
    ASSERT_EQ(job.gic, 2);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(QST2,AddGIC)\n\nr\n\n0 1\nH 0 0 0\nH 0 0 0.7\n\np\n\n0 1\nH 0 0 0\nH 0 0 1.4\n\nR(1,2)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nL(2,1,3,-1)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nFoo(1,2)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nR(1,*)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nFreezeAll\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Geom=Rotors Opt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(ModRedundant,AddGIC)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    char big[4096];
    int put = snprintf(big, sizeof(big), "# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\n");
    for (int i = 0; i < 17; i++)
        put += snprintf(big + put, sizeof(big) - (size_t)put, "R(1,2)\n");
    ASSERT_EQ(parse_text(big), -1);
}

/* Verify GIC expressions: linear bends, label definitions, references, scans and loud rejects. */
static void t_gjf_gicx(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nL(2,1,3) Freeze\n"), 1);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'L');
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nSUM=R(1,2)+R(1,3)\n"), 1);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].kind, 'X');
    ASSERT_EQ(job.mods[0].nx, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nB2=R(1,2)\n"), 1);
    ASSERT_EQ(job.mods[0].kind, 'B');
    ASSERT_EQ(job.mods[0].nx, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nA1=A(2,1,3)\nD2=sqrt(A1^2+1.0)\n"), 1);
    ASSERT_EQ(job.nmods, 2);
    ASSERT_EQ(job.mods[1].kind, 'X');
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nSUM=R(1,2)+R(1,3)\nSUM S 2 0.05\n"), 1);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(job.mods[0].nsteps, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nA1=A(2,1,3)\nSUM=R(1,2)+R(1,3)\nSUM UnFreeze\n"), 1);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nA1=A(2,1,3) S 1 0.05\nSUM=A1*2.0\nUnFreezeAll\n"), 1);
    ASSERT_EQ(job.nmods, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nFreezeAll\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nQ=ZZZ(1,2)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nQ=NOSUCH+R(1,2)\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nA1=A(2,1,3)\nA1=A(2,1,3)\n"), -1);
    char big[4096];
    int put = snprintf(big, sizeof(big), "# HF/STO-3G Opt=AddGIC\n\nt\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nQ=1");
    for (int i = 0; i < 30; i++)
        put += snprintf(big + put, sizeof(big) - (size_t)put, "+1");
    ASSERT_EQ(parse_text(big), -1);
}

/* Verify Freq differentiation triage against live G16 (gate 205785): Analytic/DiagFull name engine behavior, Cubic needs Anharmonic, Cubic=<value>/Quartic/Harm are route syntax errors in G16, numerics/models/spectra fail loud. */
static void t_gjf_freqx(void) {
    static const char *const OK[] = {
        "# HF/STO-3G Freq=Analytic\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=DiagFull\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Cubic)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Cubic,Anharmonic)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"
    };
    for (size_t i = 0; i < sizeof(OK) / sizeof(*OK); i++)
        ASSERT_EQ(parse_text(OK[i]), 1);
    static const char *const BAD[] = {
        "# HF/STO-3G Freq=Numer\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=DoubleNumer\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=EnOnly\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=TwoPoint\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=FourPoint\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=NoDiagFull\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Harm\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Print\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Cubic\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Quartic\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Step=5\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=NFreq=5\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Hessian=1e-5\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=GVPT2\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=PT2Model=GVPT2\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=NoCor\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Restart\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=ReadAnharm\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Resonances\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=RR\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=TransProp\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=SelectNormalModes\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=SaveNormalModes\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=Emission\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Quartic)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Quartic,Anharmonic)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Quartic=2e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Cubic=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Cubic=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Quartic=no)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Freq=(Anharmonic,Cubic=)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(*BAD); i++)
        ASSERT_EQ(parse_text(BAD[i]), -1);
}

/* Verify TD restart/amplitude options fail loud: the checkpoint holds no amplitudes. */
static void t_gjf_tdx(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G TD\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# HF/STO-3G TD=(Singlets,NStates=6)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    static const char *const BAD[] = {
        "# HF/STO-3G TD=Add\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G TD=Read\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G TD=Restart\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G TD=(NStates=Read)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G TD=(Singlets,Add)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(*BAD); i++)
        ASSERT_EQ(parse_text(BAD[i]), -1);
}

/* Verify atom-selection sections fail loud: selective optimization is not supported. */
static void t_gjf_atm(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=ModRedundant\n\nm\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nB 1 2 S 2 0.05\n"), 1);
    static const char *const BAD[] = {
        "# HF/STO-3G Opt=ReadOptimize\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Geom=Modify\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# HF/STO-3G Opt=ModRedundant\n\nm\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\natoms=3-6\n",
        "# HF/STO-3G Opt=ModRedundant\n\nm\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\nnotatoms=H\n",
        "# HF/STO-3G Opt=ModRedundant\n\nm\n\n0 1\nO 0 0 0\nH 0 0.75 0.58\nH 0 -0.75 0.58\n\natoms=3 C 18-30 notatoms=5\n"
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(*BAD); i++)
        ASSERT_EQ(parse_text(BAD[i]), -1);
}

/* Verify optimizer-method parity: UpdateMethod names the engine update, saddle-walk and cell/charge knobs fail loud. */
static void t_gjf_parity(void) {
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=UpdateMethod=BFGS\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(TS,UpdateMethod=Bofill)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=UpdateMethod=Powell\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=UpdateMethod=Steep\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=MaxMicroiterations=100\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=MaxEStep=600\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=NGoUp=2\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(TS,NGoDown=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=NoDownHill\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NKPoint=2,NCellMax=10)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pbc_nk, 2);
    ASSERT_EQ(job.pbc_ncell_max, 10);
    ASSERT_EQ(parse_text("# HF/STO-3G ScaleCharge=111\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G MM(VRange=5.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
}

/* Verify every parity-matrix gap ends loud or wired: per-option pins for the 198 missing options of
 * parity-matrix.json plus bare/lowercase/alias edge cases of the new Cube/Density/Population/NOENGINE wiring. */
static void t_gjf_gaps(void) {
    static const char *const OK[] = {
        "Density",
        "Cube=Density",
        "Cube=Orbitals",
        "Cube=Potential",
        "Cube=(Density,Orbitals)",
        "Population",
        "Population=NBO",
        "Polar",
        "Integral=Grid",
    };
    static const char *const BAD[] = {
        "admp=DKE",
        "admp=ElectronMass",
        "admp=NKE",
        "bd=MaxCyc",
        "bomd=NSample",
        "bomd=NTraj",
        "bomd=RTemp",
        "bomd=Sample",
        "bomd=Update",
        "cas=MaxCyc",
        "cas=Convergence",
        "cas=NPairs",
        "cas=NRoot",
        "cas=StateGuess",
        "cc=MaxCyc",
        "cc=Convergence",
        "ci=MaxCyc",
        "ci=Convergence",
        "cphf=Grid",
        "cphf=Convergence",
        "cphf=MaxInv",
        "cubegen=Alpha",
        "cubegen=Beta",
        "cubegen=CurrentDensity",
        "cubegen=MO",
        "cubegen=ShieldingDensity",
        "cubegen=Spin",
        "density=Transition",
        "densityfit=Convergence",
        "densityfit=InvToler",
        "eom=CCConvergence",
        "eom=Convergence",
        "eom=MaxCyc",
        "eom=NCISState",
        "eom=NStPIR",
        "freq=Active",
        "freq=AssignThresh",
        "freq=BlockThresh",
        "freq=BlockTol",
        "freq=Broadening",
        "freq=ClearLowFreq",
        "freq=Color",
        "freq=Coriolis",
        "freq=DFreq11",
        "freq=DFreq12",
        "freq=DFreq13",
        "freq=DFreq22",
        "freq=Damping",
        "freq=DataAdd",
        "freq=DataMod",
        "freq=DataSrc",
        "freq=DerIndex",
        "freq=DerOrder",
        "freq=DipA",
        "freq=DipB",
        "freq=EDip",
        "freq=EDipAnh",
        "freq=EDipFull",
        "freq=EDipHarm",
        "freq=EnOrd",
        "freq=ExcState",
        "freq=Final",
        "freq=FreqDepPAnh",
        "freq=FreqDepPFull",
        "freq=FreqDepPHarm",
        "freq=Frozen",
        "freq=GVPT2",
        "freq=GauHWHM",
        "freq=Gradient",
        "freq=Grain",
        "freq=HDCPT2",
        "freq=HWHM",
        "freq=Hessian",
        "freq=ITop",
        "freq=Inactive",
        "freq=Inertia",
        "freq=Initial",
        "freq=Intermediate",
        "freq=K11Min",
        "freq=K11MinI",
        "freq=K12Min",
        "freq=K13Min",
        "freq=K13MinI",
        "freq=K22Min",
        "freq=List",
        "freq=LorHWHM",
        "freq=Lower",
        "freq=MDip",
        "freq=MDipAnh",
        "freq=MDipFull",
        "freq=MDipHarm",
        "freq=MagFAnh",
        "freq=MagFFull",
        "freq=MagFHarm",
        "freq=Matrix",
        "freq=MaxBands",
        "freq=MaxC1",
        "freq=MaxC2",
        "freq=MaxFreqAc",
        "freq=MaxFreqFr",
        "freq=MaxFreqIn",
        "freq=MaxInt",
        "freq=MaxStates",
        "freq=Method",
        "freq=MinFreqAc",
        "freq=MinFreqFr",
        "freq=MinFreqIn",
        "freq=MinInd",
        "freq=MinPop",
        "freq=NFreq",
        "freq=NMOrder",
        "freq=Omega",
        "freq=OmegaMax",
        "freq=OmegaMin",
        "freq=OmegaNum",
        "freq=OmegaStep",
        "freq=PESAnh",
        "freq=PESFull",
        "freq=PESHarm",
        "freq=PT2Model",
        "freq=PolAnh",
        "freq=PolFull",
        "freq=PolHarm",
        "freq=Prescreening",
        "freq=Print",
        "freq=RedDim",
        "freq=ResonanceRaman",
        "freq=Resonances",
        "freq=RotNIter",
        "freq=Rotation",
        "freq=ScHarm",
        "freq=Scattering",
        "freq=SkipPT2",
        "freq=Source",
        "freq=Spectra",
        "freq=Spectroscopy",
        "freq=Spectrum",
        "freq=Step",
        "freq=Superpose",
        "freq=TDAutoCorr",
        "freq=Time",
        "freq=TimeDependent",
        "freq=Tolerances",
        "freq=TransProp",
        "freq=Transition",
        "freq=Upper",
        "freq=Value",
        "freq=Verbosity",
        "freq=ZAxisSymm",
        "freq=aMean",
        "freq=dAnti",
        "freq=gSymm",
        "gen=NZCore",
        "gvb=InHam",
        "integral=Acc2E",
        "integral=BasisTransform",
        "integral=ECPAcc",
        "integral=FMMNAtoms",
        "ircmax=MaxCyc",
        "mm=CRange",
        "mm=CutRad",
        "mm=Switch",
        "mm=VRange",
        "nmr=atoms",
        "nmr=notatoms",
        "pbc=CellRange",
        "pbc=NCellDFT",
        "pbc=NCellK",
        "pbc=NCellMax",
        "pbc=NCellMin",
        "polar=Step",
        "population=NEDA",
        "population=ThreshOrbitals",
        "qci=MaxCyc",
        "qci=Convergence",
        "scf=PtDensity",
        "scf=Restart",
        "scf=IDSymm",
        "scf=DSymm",
        "scrf=A0",
        "scrf=Alpha",
        "scrf=Dielectric",
        "scrf=EPSX",
        "scrf=Eps",
        "scrf=EpsInf",
        "scrf=ExtraSph",
        "scrf=MaxExtIt",
        "scrf=MxIter",
        "scrf=NSph",
        "scrf=OFac",
        "scrf=ONIOMPCM",
        "scrf=PDens",
        "scrf=QConv",
        "scrf=RMin",
        "scrf=RSolv",
        "scrf=Radii",
        "scrf=Surface",
        "zindo=Add",
        "BD",
        "CAS",
        "CASSCF",
        "CC",
        "CI",
        "CPHF",
        "CubeGen",
        "EOM",
        "GVB",
        "MM",
        "QCI",
        "SAC-CI",
        "SACCI",
        "ZINDO",
        "IRCMax",
        "NZCore",
        "Density=Check",
        "Cube=MO",
        "Cube=Spin",
        "Cube=Foo",
        "Cube=Check",
        "NMR=(GIAO,atoms)",
        "freq=step",
        "scrf=eps",
        "admp=dke",
        "mm=switch",
        "polar=STEP",
        "gen=nzcore",
    };
    char text[256];
    for (size_t i = 0; i < sizeof(OK) / sizeof(*OK); i++) {
        snprintf(text, sizeof(text), "# HF/STO-3G %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", OK[i]);
        ASSERT_EQ(parse_text(text), 1);
    }
    for (size_t i = 0; i < sizeof(BAD) / sizeof(*BAD); i++) {
        snprintf(text, sizeof(text), "# HF/STO-3G %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", BAD[i]);
        fprintf(stderr, "BAD[%zu]=%s\n", i, BAD[i]);
        ASSERT_EQ(parse_text(text), -1);
        ASSERT_TRUE(err[0] && (strstr(err, "unsupported") || strstr(err, "needs")));
    }
    /* Remapped knobs with engine readers: accept-path pins with the parsed field. */
    static const struct {
        const char *route, *field;
        double want;
    } ACC[] = {
        { "# HF/STO-3G SCRF(Eps=78.3553)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "eps_ovr", 78.3553 },
        { "# HF/STO-3G SCRF(Dielectric=36.64)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "eps_ovr", 36.64 },
        { "# HF/STO-3G SCRF(EpsInf=1.776)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "eps_inf_ovr", 1.776 },
        { "# HF/STO-3G SCRF(Solvent=acetonitrile,Eps=20.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "eps_ovr", 20.0 },
    };
    /* SCRF NonEq is the unset default (td_eq=0): explicit form must equal it bit-identically. */
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Solvent=water)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.td_eq, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Solvent=water,NonEq)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.td_eq, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(NonEquilibrium)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.td_eq, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G scrf=NonEq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.td_eq, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(NonEq=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    for (size_t i = 0; i < sizeof(ACC) / sizeof(*ACC); i++) {
        ASSERT_EQ(parse_text(ACC[i].route), 1);
        ASSERT_NEAR(!strcmp(ACC[i].field, "eps_ovr") ? job.eps_ovr : job.eps_inf_ovr, ACC[i].want, 1e-12);
    }
    ASSERT_EQ(parse_text("# HF/STO-3G IRCMax(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.irc_maxpoints, 200);
    ASSERT_EQ(parse_text("# HF/STO-3G IRCMax(MaxPoints=50)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.irc_maxpoints, 50);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NCellK=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pbc_nk, 3);
    /* Correlated MaxCyc caps with engine readers: accept-path pins with the parsed field. */
    ASSERT_EQ(parse_text("# HF/STO-3G CC(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cc_maxcyc, 200);
    ASSERT_EQ(parse_text("# HF/STO-3G QCI(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cc_maxcyc, 200);
    ASSERT_EQ(parse_text("# HF/STO-3G CI(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cc_maxcyc, 200);
    ASSERT_EQ(parse_text("# HF/STO-3G EOM(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.eom_maxcyc, 200);
    ASSERT_EQ(parse_text("# HF/STO-3G CAS(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_maxcyc, 200);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(MaxCyc=50)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_maxcyc, 50);
    ASSERT_EQ(parse_text("# HF/STO-3G Gen(NZCore=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nzcore, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G Gen(NZCore=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nzcore, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Gen(NZCore=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.nzcore, 0);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(Convergence=1e-4)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cas_conv, 1e-4, 1e-18);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(Convergence=6)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cas_conv, 6.0, 1e-12);
    ASSERT_EQ(job.cas_elec, 2);
    ASSERT_EQ(job.cas_orb, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G CAS(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# HF/STO-3G CC(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# CASSCF(MaxCyc=200)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "CASSCF needs (nelec, norb)") != NULL);
    /* CAS NRoot: only the valued CAS(NRoot=N) form with CASSCF stages (D's cas_nroot; 0/1 legacy
     * path). Bare NRoot stays in BAD above; non-positive/non-numeric and non-CASSCF stay loud. */
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(NRoot=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_nroot, 2);
    ASSERT_EQ(job.cas_elec, 2);
    ASSERT_EQ(job.cas_orb, 2);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(NRoot=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_nroot, 1);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G cas(nroot=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_nroot, 3);
    ASSERT_EQ(parse_text("# CAS(NRoot=2) CASSCF(2,2)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_nroot, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G CAS(NRoot=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "needs CASSCF") != NULL);
    ASSERT_EQ(parse_text("# MP2/STO-3G CAS(NRoot=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(NRoot=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(NRoot=x)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_EQ(parse_text("# CASSCF(2,2)/STO-3G CAS(NRoot=2,MaxCyc=50)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cas_nroot, 2);
    ASSERT_EQ(job.cas_maxcyc, 50);
    /* Exact-message pins: correctly loud, but the wording carries no unsupported/needs marker. */
    static const struct {
        const char *route;
        const char *msg;
    } EXACT[] = {
        { "# HF/STO-3G symmetry=PG\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "unsupported Symmetry option" },
        { "# HF/STO-3G oniom=ScaleCharge\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "more than one method in the route" },
        { "# HF/STO-3G ONIOM=ScaleCharge\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "more than one method in the route" },
        { "# HF/STO-3G CASSCF(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "more than one method in the route" },
    };
    for (size_t i = 0; i < sizeof(EXACT) / sizeof(*EXACT); i++) {
        ASSERT_EQ(parse_text(EXACT[i].route), -1);
        ASSERT_TRUE(strstr(err, EXACT[i].msg) != NULL);
    }
    ASSERT_EQ(parse_text("# HF/STO-3G IRC(MaxPoints=10) IRCMax(MaxCyc=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.irc_maxpoints, 3);
    /* Reader-backed flips with raw engine-domain values: accept-path pins with the parsed field. Convergence
     * forms carry the raw residual/threshold (D's engine domain: cc_tol=10 stops early, dfit_tol=1 breaks SCF);
     * MaxCyc-style caps are positive integers, scales and thresholds positive doubles, Radii names the model. */
    ASSERT_EQ(parse_text("# CCSD/STO-3G CC(Convergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cc_tol, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# QCISD/STO-3G QCI(Convergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cc_tol, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# CISD/STO-3G CI(Convergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cc_tol, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# EOMCCSD/STO-3G EOM(Convergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.eom_conv, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# EOMCCSD/STO-3G EOM(CCConvergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.eom_conv, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G CPHF(MaxCyc=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cphf_maxit, 100);
    ASSERT_EQ(parse_text("# HF/STO-3G CPHF(MaxInv=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cphf_maxit, 100);
    ASSERT_EQ(parse_text("# HF/STO-3G CPHF(Grid=Fine)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.grid_lvl, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G DensityFit(Convergence=1e-9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.dfit_tol, 1e-9, 1e-18);
    ASSERT_EQ(parse_text("# HF/STO-3G DensityFit(InvToler=1e-10)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.dfit_metric_tol, 1e-10, 1e-18);
    ASSERT_EQ(parse_text("# HF/STO-3G ADMP(ElectronMass=0.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.admp_mass, 0.2, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(MaxExtIt=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_maxextit, 100);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(MxIter=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_maxextit, 100);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(QConv=1e-7)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_qconv, 1e-7, 1e-18);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(PDens=1e-7)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_pdens, 1e-7, 1e-18);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Radii=UFF)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_radii_model, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Radii=Bondi)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_radii_model, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Radii=SMD)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_radii_model, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Alpha=1.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_radii_scale, 1.2, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(OFac=1.1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_radii_scale, 1.1, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NCellDFT=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pbc_ncell_dft, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NCellMax=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pbc_ncell_max, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(NCellMin=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pbc_ncell_min, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G PBC(CellRange=2.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.pbc_cell_range, 2.5, 1e-12);
    /* Gap-closure flips: ONIOM(ScaleCharge=X) factor, CPHF Convergence raw residual, SCRF A0/NSph/SphereOnH
     * offsets and counts, and staged extra spheres (section below the molecule). Surface stays loud: the engine
     * selects a switching kernel (0 SWIG/1 ISWIG, solv.c:215-218) while SES names a cavity-surface type with no
     * kernel mapping, so any mapping would be fabrication. RSolv/RMin stay loud (no reader; roster requests). */
    ASSERT_EQ(parse_text("# ONIOM(ScaleCharge=2.0)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.oniom_scale, 2.0, 1e-12);
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM7)=EmbedCharge ONIOM(ScaleCharge=2.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.oniom_scale, 2.0, 1e-12);
    ASSERT_EQ(job.oniom_embed, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G CPHF(Convergence=1e-3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cphf_conv, 1e-3, 1e-18);
    ASSERT_EQ(parse_text("# HF/STO-3G CPHF(Convergence=8)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.cphf_conv, 8.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(A0=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_a0, 0.5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(NSph=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_nsph, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(SphereOnH)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_sphere_on_h, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF=SphereOnH\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_sphere_on_h, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(SphereOnH=Yes)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_sphere_on_h, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(SphereOnH=No)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_sphere_on_h, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(ExtraSph)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n0.0 0.0 2.0 1.5\n"), 1);
    ASSERT_EQ(job.solv_nextra, 1);
    ASSERT_NEAR(job.solv_extra_xyz[2], 2.0, 1e-12);
    ASSERT_NEAR(job.solv_extra_rad[0], 1.5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(RSolv=0.8)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_rsolv, 0.8, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(RMin=2.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_rmin, 2.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(RMin=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_rmin, 0.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(RSolv=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_rsolv, 0.5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(RMin=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_rmin, 0.5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(A0=4.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.solv_a0, 4.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(NSph=60)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_nsph, 60);
    /* Valued keep-loud pins: non-positive or unknown values of flipped options still fail, as do the knobs
     * with no reader (Surface family) and the effectless ONIOM spellings (bare =ScaleCharge suffix,
     * layer-less forms). */
    ASSERT_EQ(parse_text("# HF/STO-3G ADMP(DKE=0.05)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.md_dke, 0.05, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G ADMP(NKE=0.02)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.md_dke, 0.02, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G BOMD(NTraj=4,RTemp=300.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.md_ntraj, 4);
    ASSERT_NEAR(job.md_rtemp, 300.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G BOMD(NSample=3,Sample=Boltzmann)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.md_ntraj, 3);
    ASSERT_EQ(parse_text("# HF/STO-3G Polar(Step=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.polar_step, 0.0002, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Pop(ThreshOrbitals=5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pop_mo, 1);
    ASSERT_NEAR(job.pop_thresh, 1e-5, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Surface=ISWIG)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_surface, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF(Surface=SWIG)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.solv_surface, 0);
    ASSERT_EQ(parse_text("# HF/STO-3G BOMD(Sample=Thermal)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.md_ntraj, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,PT2Model=VPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 0.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,PT2Model=HDCPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 200.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,Resonances)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 200.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,Resonances=None)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 0.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,RedDim=(1-3))\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.vpt2_reddim_n, 3);
    ASSERT_EQ(job.vpt2_reddim_idx[0], 0);
    ASSERT_EQ(job.vpt2_reddim_idx[2], 2);
    ASSERT_EQ(parse_text("# HF/STO-3G Pop(Orbitals)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pop_mo, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Polar(Step=10000)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.polar_step, 1.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G ADMP(DKE=0.05,ElectronMass=0.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.md_dke, 0.05, 1e-12);
    ASSERT_NEAR(job.admp_mass, 0.2, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,GVPT2,K11Min=180,RedDim=(1-2,4))\n\nt\n\n0 1\nO 0 0 0\nH 0 .75 .58\nH 0 -.75 .58\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 180.0, 1e-12);
    ASSERT_EQ(job.vpt2_reddim_n, 3);
    ASSERT_EQ(job.vpt2_reddim_idx[2], 3);
    ASSERT_EQ(parse_text("# HF/STO-3G Pop=(NBO,ThreshOrbitals=4)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.pop_mo, 1);
    ASSERT_NEAR(job.pop_thresh, 1e-4, 1e-12);
    ASSERT_EQ(job.prop_flags & 16, 16);
    ASSERT_EQ(parse_text("# HF/STO-3G SCRF=(CPCM,Solvent=Acetonitrile,Surface=ISWIG)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cpcm, 1);
    ASSERT_EQ(job.solv_surface, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G Int=(Acc2E=12,ECPAcc=10,BasisTransform=8)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.int_acc2e, 1e-12, 1e-18);
    ASSERT_NEAR(job.int_ecpacc, 1e-10, 1e-16);
    ASSERT_NEAR(job.int_basistransform, 1e-8, 1e-14);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,GVPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 200.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,HDCPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 200.0, 1e-12);
    ASSERT_EQ(parse_text("# HF/STO-3G Freq=(Anharmonic,PT2Model=GVPT2,K11Min=150,K11MinI=10,K12Min=180,K13Min=190,K13MinI=12,K22Min=120,RedDim=(1,3))\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_NEAR(job.vpt2_k11min, 150.0, 1e-12);
    ASSERT_NEAR(job.vpt2_k11mini, 10.0, 1e-12);
    ASSERT_NEAR(job.vpt2_k12min, 180.0, 1e-12);
    ASSERT_NEAR(job.vpt2_k13min, 190.0, 1e-12);
    ASSERT_NEAR(job.vpt2_k13mini, 12.0, 1e-12);
    ASSERT_NEAR(job.vpt2_k22min, 120.0, 1e-12);
    ASSERT_EQ(job.vpt2_reddim_n, 2);
    ASSERT_EQ(job.vpt2_reddim_idx[0], 0);
    ASSERT_EQ(job.vpt2_reddim_idx[1], 2);
    static const char *const LOUD[] = {
        "ADMP(DKE=0)",
        "ADMP(DKE=-1)",
        "ADMP(NKE=0)",
        "ADMP(NKE=x)",
        "BOMD(NKE=0.1)",
        "BOMD(NSample=0)",
        "BOMD(NSample=-1)",
        "BOMD(NTraj=0)",
        "BOMD(NTraj=-1)",
        "BOMD(NTraj=2,ReadVelocity)",
        "BOMD(Sample=Local)",
        "BOMD(Update=4)",
        "BOMD(RTemp=0)",
        "BOMD(RTemp=-1)",
        "Freq=(HDCPT2)",
        "Freq=(RedDim=(1,2))",
        "Freq=(Anharmonic,PT2Model=Bogus)",
        "Freq=(Anharmonic,K11Min=0)",
        "Freq=(Anharmonic,K11MinI=0)",
        "Freq=(Anharmonic,K12Min=0)",
        "Freq=(Anharmonic,K13Min=0)",
        "Freq=(Anharmonic,K13MinI=0)",
        "Freq=(Anharmonic,K22Min=0)",
        "Freq=(Anharmonic,RedDim=0)",
        "Freq=(Anharmonic,RedDim=2-1)",
        "Freq=(Anharmonic,RedDim=)",
        "Int=Acc2E=0",
        "Int=Acc2E=21",
        "Int=ECPAcc=0",
        "Int=ECPAcc=21",
        "Int=BasisTransform=0",
        "Int=BasisTransform=21",
        "BD(MaxCyc=200)",
        "IRCMax(MaxCyc=0)",
        "IRCMax(Foo=1)",
        "SCRF(Eps=0.5)",
        "SCRF(EpsInf=0.5)",
        "SCRF(Surface=SES)",
        "SCRF(ExtraSph=13)",
        "SCRF(EPSX=78.3)",
        "NMR(Atoms=0)",
        "NMR(Atoms=)",
        "NMR(Atoms=2-1)",
        "NMR(NotAtoms=x)",
        "NMR(Atoms)",
        "NMR(NotAtoms)",
        "NMR(GIAO,Bogus)",
        "Gen(NZCore=x)",
        "Polar(Step=0)",
        "Polar(Step=-1)",
        "Polar(Step=10001)",
        "Polar(Step=x)",
        "Pop(ThreshOrbitals=0)",
        "Pop(ThreshOrbitals=21)",
        "Pop(ThreshOrbitals=x)",
        "Pop(NEDA)",
        "CC(Convergence=0)",
        "EOM(CCConvergence=0)",
        "CPHF(MaxCyc=0)",
        "CPHF(Grid=Bogus)",
        "DensityFit(Convergence=0)",
        "DensityFit(InvToler=-1)",
        "ADMP(ElectronMass=0)",
        "SCRF(Alpha=0)",
        "SCRF(Radii=XYZ)",
        "SCRF(RSolv=0)",
        "SCRF(RSolv=-1)",
        "SCRF(RMin=-0.5)",
        "SCRF(MaxExtIt=0)",
        "SCRF(QConv=0)",
        "PBC(NCellMax=0)",
        "PBC(CellRange=0)",
        "ONIOM(ScaleCharge=0)",
        "ONIOM(ScaleCharge=x)",
        "CPHF(Convergence=0)",
        "CAS(NRoot=0)",
        "SCRF(A0=x)",
        "SCRF(NSph=0)",
        "SCRF(SphereOnH=Maybe)",
    };
    for (size_t i = 0; i < sizeof(LOUD) / sizeof(*LOUD); i++) {
        snprintf(text, sizeof(text), "# HF/STO-3G %s\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", LOUD[i]);
        ASSERT_EQ(parse_text(text), -1);
        ASSERT_TRUE(err[0] && (strstr(err, "unsupported") || strstr(err, "needs")));
    }
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM7)=ScaleCharge\n\nt\n\n0 1\nO 0 0 0 H\nH 0 0.757 0.586 H\nH 0 -0.757 0.586 L H 1\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported ONIOM option: ScaleCharge") != NULL);
}
static void t_gjf_bad(void) {
    static const char *const BAD[] = {
        "# scrf=cosmo\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# scrf=(solvent=ether2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# temperature=300\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# freq pressure=-1\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# force freq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# rohf guess=mix\n\nt\n\n0 2\nH 0 0 0\n",
        "# hf/not-a-basis\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# opt td=root=5\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# 5d 6d\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "#\n\nt\n\n0 1\nH 0 0 0\n",
        "# rhf\n\nt\n\n0 2\nH 0 0 0\n",
        "# uhf td\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "#\n\nt\n\n0 4\nH 0 0 0\n",
        "#\n\nt\n\n0 1\nQq 0 0 0\n",
        "#\n\nt\n\n0 1\nH 0 0 0\nH 0 0 0\n",
        "#\n\nt\n\n0 1\nH\nH 1 r\n\n",
        "%chk=\n#\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# opt\n\nt\n\n0 1\nH -1 0 0 0\nH 0 0 0 .7\n",
        "# td=(nstates=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# opt=maxcycle=0\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# rhf guess=mix\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# int=acc2e=0\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# hf scf=(ptdensity=5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "# hf scf=(restart)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .7\n",
        "#\n\nt\n\n0 1\nH 0 0 0\nH-Ghost 0 0 3\n",
        "#\n\nt\n\n0 1\nH 0 0 0\nH-Bq 0 0 3\n",
        "#\n\nt\n\n0 1\nH 0 0 0\nBq 0 0 3\n",
    };
    for (size_t i = 0; i < sizeof(BAD) / sizeof(BAD[0]); i++) {
        ASSERT_EQ(parse_text(BAD[i]), -1);
        ASSERT_TRUE(err[0]);
    }
    ASSERT_EQ(parse_text("#\n\nt\n\n0 1\nH 0 0 0\nH-Ghost 0 0 3\n"), -1);
    ASSERT_TRUE(strstr(err, "ghost atoms are not supported") != NULL);
    ASSERT_EQ(parse_text("#\n\nt\n\n0 1\nH 0 0 0\n"), -1);
    ASSERT_TRUE(strstr(err, "and     1 electrons") != NULL);

    /* Official G16 solvent aliases, new solvents, SCRF=(Generic,Read), functionals, and route options */
    static const char *const G16_OK[] = {
        "# b3lyp/sto-3g scrf=(pcm,solvent=DMF)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b3lyp/sto-3g scrf=(smd,solvent=THF)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b3lyp/sto-3g scrf=(pcm,solvent=DCM)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b3lyp/sto-3g scrf=(pcm,solvent=EthylAcetate)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b3lyp/sto-3g scrf=(pcm,solvent=Sulfolane)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b3lyp/sto-3g scrf=(pcm,solvent=NMP)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# lc-wpbe/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# hseh1pbe/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# r2scan/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# b97d3/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# pbe0-dh/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# mpw2plyp/sto-3g\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# tpsstpss/sto-3g scale=0.9614 10f\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# m06-l/sto-3g opt=(tight,readfc) scf=(ediis,soscf) freq=(hpmodes,projected)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
        "# lsda/sto-3g guess=(tcheck,only) pop=(full,merzkollman,npa) int=(grid=99590,noxctest) symmetry=loose density=current\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n",
    };
    for (size_t i = 0; i < sizeof(G16_OK) / sizeof(G16_OK[0]); i++)
        ASSERT_EQ(parse_text(G16_OK[i]), 1);
    ASSERT_EQ(parse_text("# b3lyp/sto-3g scrf=(smd,generic,read)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nEps=12.5\nEpsInf=2.1\nHBondAcidity=0.25\nHBondBasicity=0.45\n\n"), 1);
    ASSERT_NEAR(job.eps_ovr, 12.5, 1e-12);
    ASSERT_NEAR(job.eps_inf_ovr, 2.1, 1e-12);
    ASSERT_NEAR(job.smd_a_ovr, 0.25, 1e-12);
    ASSERT_NEAR(job.smd_b_ovr, 0.45, 1e-12);
}

/* Edge inputs parsers meet in the wild: mixed case, tab/CR whitespace, duplicate
 * options with last-wins staging, integer boundaries, empty sections, ghost atoms,
 * ONIOM/Gen edge forms, overlong routes and control bytes. Rejects pin the loud marker;
 * accepts pin the staged values (parse is exact, no tolerance fitting). */
static void t_gjf_edge(void) {
    /* mixed-case keywords are accepted (matching is case-insensitive throughout) */
    ASSERT_EQ(parse_text("# hF/sTo-3G sP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.func, GJF_HF);
    ASSERT_EQ(job.work, GJF_SP);
    ASSERT_EQ(job.natm, 2);
    ASSERT_EQ(parse_text("# B3LYP/6-31G(d,p) oPt fReQ\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.work, GJF_OPT);
    ASSERT_TRUE(job.freq);
    /* tab and CR whitespace behave like spaces and CRLF */
    ASSERT_EQ(parse_text("# HF/STO-3G\tSP\n\nt\n\n0\t1\nH\t0\t0\t0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.charge, 0);
    ASSERT_EQ(job.mult, 1);
    ASSERT_EQ(job.natm, 2);
    ASSERT_EQ(parse_text("# HF/STO-3G SP\r\n\r\nt\r\n\r\n0 1\r\nH 0 0 0\r\nH 0 0 .74\r\n\r\n"), 1);
    ASSERT_EQ(job.natm, 2);
    /* duplicates: two methods / two bases stay loud, repeated caps keep the last value */
    ASSERT_EQ(parse_text("# HF B3LYP/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "more than one method") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G 6-31G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "more than one basis set") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(MaxCycle=50,MaxCycle=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.scf_maxit, 100);
    ASSERT_EQ(parse_text("# HF/STO-3G Opt=(MaxCycle=7,MaxCycle=9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.opt_maxit, 9);
    /* integer boundaries: 1 and 1000000 stage, 0 and 1000001 stay loud */
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(MaxCycle=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.scf_maxit, 1);
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(MaxCycle=1000000)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.scf_maxit, 1000000);
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(MaxCycle=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "MaxCycle needs a positive number") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(MaxCycle=1000001)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "MaxCycle needs a positive number") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G SCF=(Conver=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "SCF Conver needs 1 to 14") != NULL);
    ASSERT_EQ(parse_text("# CCSD/STO-3G CC(MaxCyc=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.cc_maxcyc, 1);
    /* empty sections and a missing charge/multiplicity line stay loud */
    ASSERT_EQ(parse_text("# HF/STO-3G\n\nt\n\n0 1\n"), -1);
    ASSERT_TRUE(strstr(err, "missing molecule specification") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G\n\nt\n\n\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "expected the charge and multiplicity line") != NULL);
    /* ghost atoms stay loud in any letter case */
    ASSERT_EQ(parse_text("#\n\nt\n\n0 1\nH 0 0 0\nH-gHoSt 0 0 3\n"), -1);
    ASSERT_TRUE(strstr(err, "ghost atoms are not supported") != NULL);
    /* ONIOM edge forms: paren-less / single-layer / bad-suffix loud, bare two-layer staged */
    ASSERT_EQ(parse_text("# ONIOM\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "ONIOM needs (High:Low)") != NULL);
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "ONIOM requires 2 or 3 layers") != NULL);
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM7)=BadOpt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported ONIOM option") != NULL);
    ASSERT_EQ(parse_text("# ONIOM(HF/STO-3G:PM7)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.oniom_layers, 2);
    ASSERT_EQ(job.oniom_embed, 0);
    /* Gen edge forms: missing section / missing potentials loud, mixed-case valid staged */
    ASSERT_EQ(parse_text("# HF/Gen\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n"), -1);
    ASSERT_TRUE(strstr(err, "Gen needs a basis set section") != NULL);
    ASSERT_EQ(parse_text("# HF/GenECP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n"), -1);
    ASSERT_TRUE(strstr(err, "GenECP needs the potentials") != NULL);
    ASSERT_EQ(parse_text("# hF/gEn\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n"), 1);
    ASSERT_TRUE(!strcmp(job.basis, "gen"));
    /* control bytes: SOH in the route is no keyword, DEL in the title is free text */
    ASSERT_EQ(parse_text("# HF/STO-3G\x01 SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), -1);
    ASSERT_TRUE(strstr(err, "unsupported keyword") != NULL);
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\nt\x7f\n\n0 1\nH 0 0 0\nH 0 0 .74\n"), 1);
    ASSERT_EQ(job.natm, 2);
    /* a route longer than GJF_TEXT stays loud instead of truncating silently */
    {
        static char big[4096];
        int n = snprintf(big, sizeof(big), "# HF/STO-3G SP\n");
        for (int i = 0; i < 60 && n > 0 && n < (int)sizeof(big) - 24; i++)
            n += snprintf(big + (size_t)n, sizeof(big) - (size_t)n, "# Opt=(MaxCycle=100)\n");
        n += snprintf(big + (size_t)n, sizeof(big) - (size_t)n, "\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n");
        (void)n;
        ASSERT_EQ(parse_text(big), -1);
        ASSERT_TRUE(strstr(err, "route section is too long") != NULL);
    }
}

/* Verify mixed Cartesian + Z-matrix, dummy atoms (X/XX), Variables/Constants, -var, and atom qualifiers. */
static void t_gjf_mixed(void) {
    static const char *BENZ_DIMER = "%chk=benzene-slippedparalell-38_b3lyp_aug-cc-pvtz_sp.chk\n"
                                    "#p b3lyp/aug-cc-pvtz counterpoise=2 sp\n"
                                    "\n"
                                    "Title Card Required\n"
                                    "\n"
                                    "0 1 0 1 0 1\n"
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
                                    "Variables:\n"
                                    "R1 3.8\n";
    ASSERT_EQ(parse_text(BENZ_DIMER), 1);
    ASSERT_EQ(job.natm, 24);
    ASSERT_EQ(job.counterpoise, 2);
    ASSERT_EQ(job.frag_count, 2);
    ASSERT_EQ(job.func, GJF_B3LYP);
    ASSERT_EQ(job.work, GJF_SP);
    ASSERT_TRUE(!strcmp(job.basis, "augccpvtz"));
    ASSERT_EQ(job.charge, 0);
    ASSERT_EQ(job.mult, 1);
    ASSERT_EQ(job.frag_chg[0], 0);
    ASSERT_EQ(job.frag_mult[0], 1);
    ASSERT_EQ(job.frag_chg[1], 0);
    ASSERT_EQ(job.frag_mult[1], 1);
    for (int i = 0; i < 12; i++) {
        ASSERT_EQ(job.frag_idx[i], 1);
        ASSERT_EQ(job.z[i], i < 6 ? 6 : 1);
    }
    for (int i = 12; i < 24; i++) {
        ASSERT_EQ(job.frag_idx[i], 2);
        ASSERT_EQ(job.z[i], i < 18 ? 6 : 1);
    }
    /* C-C = 1.39328 A, C-H = 1.08096 A in both rings */
    for (int r = 0; r < 2; r++) {
        const int off = 12 * r;
        for (int k = 0; k < 6; k++) {
            ASSERT_NEAR(atom_dist(off + k, off + (k + 1) % 6), 1.39328, 1e-5);
            ASSERT_NEAR(atom_dist(off + k, off + 6 + k), 1.08096, 1e-5);
        }
    }
    /* Ring 1 at z=0, Ring 2 parallel at z=3.8*sin(63 deg), centroid distance = 3.8 A */
    double c1[3] = { 0, 0, 0 }, c2[3] = { 0, 0, 0 };
    const double ang_per_bohr = 1.0 / 1.8897261246257702;
    const double z_sep = 3.8 * sin(63.0 * 0.017453292519943295);
    for (int k = 0; k < 6; k++) {
        for (int d = 0; d < 3; d++) {
            c1[d] += job.xyz[3 * k + d] * ang_per_bohr / 6.0;
            c2[d] += job.xyz[3 * (12 + k) + d] * ang_per_bohr / 6.0;
        }
        ASSERT_NEAR(job.xyz[3 * k + 2] * ang_per_bohr, 0.0, 1e-5);
        ASSERT_NEAR(job.xyz[3 * (12 + k) + 2] * ang_per_bohr, z_sep, 1e-5);
    }
    const double dc = sqrt((c2[0] - c1[0]) * (c2[0] - c1[0]) + (c2[1] - c1[1]) * (c2[1] - c1[1]) + (c2[2] - c1[2]) * (c2[2] - c1[2]));
    ASSERT_NEAR(dc, 3.8, 1e-5);

    /* XX dummy atom, symbolic Cartesians with unary -var/+var, case-insensitive Variables/Constants */
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\nxx\n\n0 1\nXX 0 0 0\nH(Fragment=1,Iso=2,Spin=1,Freeze=0) 0 0 -z0\nH(Fragment=2) 0 0 +Z0\nVariables:\nz0 0.37\n"), 1);
    ASSERT_EQ(job.natm, 2);
    ASSERT_EQ(job.frag_idx[0], 1);
    ASSERT_EQ(job.frag_idx[1], 2);
    ASSERT_NEAR(job.iso_mass[0], 2.0, 1e-12);
    ASSERT_NEAR(atom_dist(0, 1), 0.74, 1e-9);

    /* Freeze qualifier in Opt stays rejected */
    ASSERT_EQ(parse_text("# HF/STO-3G Opt\n\nfrz\n\n0 1\nH(Freeze) 0 0 0\nH 0 0 0.74\n"), -1);

    /* Z-matrix two-bond-angle format (format = 1 and -1) */
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\ntet\n\n0 1\nC\nH 1 1.09\nH 1 1.09 2 109.4712206\nH 1 1.09 2 109.4712206 3 109.4712206 1\nH 1 1.09 2 109.4712206 3 109.4712206 -1\n"), 1);
    ASSERT_EQ(job.natm, 5);
    for (int i = 1; i < 5; i++)
        ASSERT_NEAR(atom_dist(0, i), 1.09, 1e-6);
    for (int i = 1; i < 5; i++)
        for (int j = i + 1; j < 5; j++)
            ASSERT_NEAR(atom_dist(i, j), 1.09 * sqrt(8.0 / 3.0), 1e-5);

    /* Phosphorine T-shaped dimer: mixed Cartesian + Z-matrix with negative bond angle (-90 deg), dummy atoms, Counterpoise=2. */
    const char *PHOS = "#p b3lyp/aug-cc-pvtz counterpoise=2 sp\n"
                       "\n"
                       "phosphorine-tshaped-52\n"
                       "\n"
                       "0 1 0 1 0 1\n"
                       "C(Fragment=1) 0 0.0000000  -1.3820480  0.0000000\n"
                       "C(Fragment=1) 0 1.3075950  -0.9063730  0.0000000\n"
                       "C(Fragment=1) 0 1.6261410  0.4506940  0.0000000\n"
                       "C(Fragment=1) 0 0.6544740  1.4501840  0.0000000\n"
                       "C(Fragment=1) 0 -0.7114230  1.1849040  0.0000000\n"
                       "P(Fragment=1) 0 -1.4327000  -0.3971000  0.0000000\n"
                       "H(Fragment=1) 0 2.6687110  0.7396420  0.0000000\n"
                       "H(Fragment=1) 0 -0.1499430  -2.4556630  0.0000000\n"
                       "H(Fragment=1) 0 2.1207840  -1.6227990  0.0000000\n"
                       "H(Fragment=1) 0 0.9828670  2.4829970  0.0000000\n"
                       "H(Fragment=1) 0 -1.3926470  2.0281510  0.0000000\n"
                       "X(Fragment=1) 0 0.0967205  0.0267970  0.0000000\n"
                       "X(Fragment=2) 12 R1 6 -90.0000000  1 90.0000000\n"
                       "C(Fragment=2) 13 1.4121600  12 70.5813300  6 90.0000000\n"
                       "C(Fragment=2) 14 1.3914278  13 66.0823700  12 180.0000000\n"
                       "C(Fragment=2) 15 1.3939521  14 123.2002575  13 0.0000000\n"
                       "C(Fragment=2) 16 1.3939573  15 122.5987231  14 0.0000000\n"
                       "C(Fragment=2) 17 1.3914195  16 123.2003537  15 0.0000000\n"
                       "P(Fragment=2) 14 1.7386063  15 125.5020790  16 0.0000000\n"
                       "H(Fragment=2) 16 1.0818702  15 118.7006557  14 180.0000000\n"
                       "H(Fragment=2) 14 1.0840351  15 117.9409053  16 180.0000000\n"
                       "H(Fragment=2) 15 1.0837631  14 118.6293901  19 180.0000000\n"
                       "H(Fragment=2) 17 1.0837641  16 118.1701082  15 180.0000000\n"
                       "H(Fragment=2) 18 1.0840349  17 117.9423287  16 180.0000000\n"
                       "Variables:\n"
                       "R1 5.2\n\n";
    ASSERT_EQ(parse_text(PHOS), 1);
    ASSERT_EQ(job.natm, 22);
    ASSERT_EQ(job.counterpoise, 2);
    static const double phos_g16[22][3] = {
        {0.000000, -1.382048, 0.000000},
        {1.307595, -0.906373, 0.000000},
        {1.626141, 0.450694, 0.000000},
        {0.654474, 1.450184, 0.000000},
        {-0.711423, 1.184904, 0.000000},
        {-1.432700, -0.397100, 0.000000},
        {2.668711, 0.739642, 0.000000},
        {-0.149943, -2.455663, 0.000000},
        {2.120784, -1.622799, 0.000000},
        {0.982867, 2.482997, 0.000000},
        {-1.392647, 2.028151, 0.000000},
        {0.452442, -1.256647, 4.730501},
        {0.423290, -1.151467, 6.117642},
        {0.096720, 0.026798, 6.787078},
        {-0.229855, 1.205083, 6.117667},
        {-0.259016, 1.310295, 4.730538},
        {0.096720, 0.026798, 3.612923},
        {0.096723, 0.026786, 7.868948},
        {0.718083, -2.215078, 4.299251},
        {0.665703, -2.026091, 6.709936},
        {-0.472264, 2.079692, 6.709987},
        {-0.524657, 2.268726, 4.299287}
    };
    for (int a = 0; a < 22; a++) {
        ASSERT_EQ(job.frag_idx[a], a < 11 ? 1 : 2);
        for (int d = 0; d < 3; d++)
            ASSERT_NEAR(job.xyz[3 * a + d] * ang_per_bohr, phos_g16[a][d], 1e-6);
    }

    /* Angle wrapping: (-theta, phi) == (theta, phi + 180) and (360 - theta, phi) == (-theta, phi). */
    double p_neg[3], p_pos[3], p_gt180[3];
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\nneg\n\n0 2\nC 0 0 0\nC 1.4 0 0\nC 1.4 1.4 0\nH 2 1.1 1 -65.0 3 40.0\n"), 1);
    memcpy(p_neg, &job.xyz[9], 3 * sizeof(double));
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\npos\n\n0 2\nC 0 0 0\nC 1.4 0 0\nC 1.4 1.4 0\nH 2 1.1 1 65.0 3 220.0\n"), 1);
    memcpy(p_pos, &job.xyz[9], 3 * sizeof(double));
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\ngt180\n\n0 2\nC 0 0 0\nC 1.4 0 0\nC 1.4 1.4 0\nH 2 1.1 1 295.0 3 40.0\n"), 1);
    memcpy(p_gt180, &job.xyz[9], 3 * sizeof(double));
    for (int d = 0; d < 3; d++) {
        ASSERT_NEAR(p_neg[d], p_pos[d], 1e-12);
        ASSERT_NEAR(p_neg[d], p_gt180[d], 1e-12);
    }

    /* Linear chain with 180 deg bond angle over collinear references must succeed. */
    ASSERT_EQ(parse_text("# HF/STO-3G SP\n\nlin\n\n0 1\nH\nC 1 1.06\nC 2 1.20 1 180.0\nH 3 1.06 2 180.0 1 0.0\n"), 1);
    ASSERT_EQ(job.natm, 4);
    ASSERT_NEAR(atom_dist(0, 3), 3.32, 1e-9);
}

int main(void) {
    t_gjf_cart();
    t_gjf_rte();
    t_gjf_frq();
    t_gjf_zmat();
    t_gjf_lnk();
    t_gjf_crlf();
    t_gjf_rst();
    t_gjf_gen();
    t_gjf_ecp();
    t_gjf_fn();
    t_gjf_spn();
    t_gjf_slv();
    t_gjf_mix();
    t_gjf_xc();
    t_gjf_ro();
    t_gjf_stb();
    t_gjf_pol();
    t_gjf_ts();
    t_gjf_rel();
    t_gjf_dsp();
    t_gjf_rsh();
    t_gjf_phf();
    t_gjf_qst();
    t_gjf_prp();
    t_gjf_chg();
    t_gjf_oniom();
    t_gjf_md();
    t_gjf_pbc();
    t_gjf_p4a();
    t_gjf_p4b();
    t_gjf_p4c();
    t_gjf_p4d();
    t_gjf_iop();
    t_gjf_gic();
    t_gjf_gicx();
    t_gjf_parity();
    t_gjf_freqx();
    t_gjf_tdx();
    t_gjf_atm();
    t_gjf_gaps();
    t_gjf_bad();
    t_gjf_edge();
    {
        const char *VEL = "# hf/sto-3g bomd=readvelocity\n\nh2\n\n0 1\nH 0 0 0\nH 0 0 0.74\n\n0.01 0.0 0.0\n-0.01 0.0 0.0\n\n";
        const char *cur = VEL;
        char err[256] = "";
        ASSERT_EQ(gjf_next(&cur, &job, err, sizeof(err)), 1);
        ASSERT_EQ(job.md_readv, 1);
        ASSERT_NEAR(job.md_vel[0], 0.01, 1e-12);
        ASSERT_NEAR(job.md_vel[3], -0.01, 1e-12);
    }
    t_gjf_mixed();
    return _gdft_nfail ? EXIT_FAILURE : EXIT_SUCCESS;
}
