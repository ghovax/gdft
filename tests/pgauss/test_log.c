/* Gaussian logs, against synthetic native-format fragments. */
#include "test.h"
#include "pgauss/pg_tbl.h"

#define PARSE(s) pg_parse_log(a, (s), strlen(s), NULL, NULL)

static const char _log[] =
    " Initial command:\n #p B3LYP/STO-3G opt freq\n ----\n #p B3LYP/STO-3G opt freq\n ----\n"
    " Charge =  0 Multiplicity = 1\n"
    "                         Standard orientation:\n"
    " ---------------------------------------------------------------------\n"
    " Center     Atomic      Atomic             Coordinates (Angstroms)\n"
    " Number     Number       Type             X           Y           Z\n"
    " ---------------------------------------------------------------------\n"
    "      1          8           0        0.000000    0.000000    0.117300\n"
    "      2          1           0        0.000000    0.757200   -0.469200\n"
    "      3          1           0        0.000000   -0.757200   -0.469200\n"
    " ---------------------------------------------------------------------\n"
    " SCF Done:  E(RB3LYP) =  -75.0000000     A.U. after    9 cycles\n"
    " Normal termination of Gaussian 16.\n";

static void t_job(pg_arena *a) {
    pg_val *r = PARSE(_log);
    ASSERT_STR(STRAT(r, "status.state"), "complete");
    ASSERT_EQ(LENAT(r, "jobs"), 1);
    ASSERT_STR(STRAT(r, "jobs.0.route"), "#p B3LYP/STO-3G opt freq");
    ASSERT_EQ(NUMAT(r, "jobs.0.multiplicity"), 1);
    ASSERT_EQ(NUMAT(r, "jobs.0.scf_history.0.energy"), -75);
    ASSERT_EQ(NUMAT(r, "jobs.0.scf_history.0.cycles"), 9);
    ASSERT_STR(STRAT(r, "jobs.0.geometries.0.frame"), "standard");
    ASSERT_NEAR(pg_fi(pg_path(r, "jobs.0.geometries.0.vectors"), 5), -0.4692, 0);
    ASSERT_STR(STRAT(r, "jobs.0.coverage.scf.state"), "available");
    ASSERT_STR(STRAT(r, "jobs.0.coverage.td.state"), "not_requested");
    ASSERT_STR(STRAT(r, "jobs.0.coverage.optimization.state"), "not_printed");
}

static void t_states(pg_arena *a) {
    pg_val *r = PARSE("");
    ASSERT_STR(STRAT(r, "status.state"), "unfinished");
    ASSERT_EQ(LENAT(r, "jobs"), 0);
    /* a line still being written is left out; control variables are not warnings */
    r = PARSE("Initial command:\n #p B3LYP/STO-3G\n --------\n IWarn = 0\n Warning -- real concern\n"
              " SCF Done: E(RB3LYP) = -10.0 A.U. after 5 cycles\n Frequencies -- -12.");
    ASSERT_STR(STRAT(r, "status.state"), "unfinished");
    ASSERT_EQ(LENAT(r, "jobs.0.warnings"), 1);
    ASSERT_STR(STRAT(r, "jobs.0.warnings.0"), "Warning -- real concern");
    ASSERT_EQ(LENAT(r, "jobs.0.frequencies"), 0);
    ASSERT_EQ(LENAT(r, "jobs.0.scf_history"), 1);
    static const char *const fatal[] = {
        "QPErr --- A syntax error was detected in the input line.",
        "The combination of multiplicity 1 and 1 electrons is impossible.",
        "Atomic number out of range for 6-31G basis set.",
        "FileIO operation on non-existent file.",
        "Error in internal coordinate system.",
        "Not enough memory to run at all.",
        "Diagonalization in DiagDN via DSPEV failed."};
    for (size_t i = 0; i < sizeof(fatal) / sizeof(*fatal); i++) {
        r = PARSE(pg_fmt(a, "Initial command:\n%s\n", fatal[i]));
        ASSERT_STR(STRAT(r, "status.state"), "failed");
        ASSERT_STR(STRAT(r, "jobs.0.errors.0.message"), fatal[i]);
    }
    /* expected jobs and option validation */
    const pg_logopt two = {NULL, 0, 2}, bad = {"1; rm", 0, 0}, negative = {NULL, 0, -1};
    r = pg_parse_log(a, _log, strlen(_log), NULL, &two);
    ASSERT_STR(STRAT(r, "status.state"), "unfinished");
    ASSERT_TRUE(!pg_parse_log(a, _log, strlen(_log), NULL, &bad));
    ASSERT_TRUE(!pg_parse_log(a, _log, strlen(_log), NULL, &negative));
    ASSERT_STR(STRAT(pg_read_log(a, "/nonexistent.log", NULL), "status.state"), "missing");
}

static void t_linked(pg_arena *a) {
    pg_val *r = PARSE(pg_fmt(a, "%s%s", _log, _log));
    ASSERT_EQ(LENAT(r, "jobs"), 2);
    ASSERT_EQ(LENAT(r, "status.jobs"), 2);
}

/* cut at every line: the reader must neither crash nor call a cut log complete */
static void t_truncated(pg_arena *a) {
    const size_t n = strlen(_log);
    for (size_t cut = 0; cut + 40 < n; cut += 7) {
        pg_arena_reset(a);
        pg_val *r = pg_parse_log(a, _log, cut, NULL, NULL);
        ASSERT_TRUE(r != NULL && strcmp(STRAT(r, "status.state"), "complete"));
    }
}

static void t_lines(pg_arena *a) {
    pg_val *r = PARSE(_log);
    pg_val *c = pg_account(a, _log, strlen(_log), pg_get(r, "jobs"));
    ASSERT_EQ(NUMAT(c, "lines"), 17);
    ASSERT_EQ(NUMAT(c, "rules.orientation"), 9);
    ASSERT_EQ(LENAT(c, "unaccounted"), 0);
    static const char odd[] = " Initial command:\n a line no rule knows about zzqx\n";
    c = pg_account(a, odd, strlen(odd), pg_get(PARSE(odd), "jobs"));
    ASSERT_TRUE(LENAT(c, "unaccounted") + LENAT(c, "unverified") + (size_t)NUMAT(c, "decoded") <= 2);
    ASSERT_TRUE(pg_tbl_nrules > 0);
}

static void t_archive(pg_arena *a) {
    static const char entry[] =
        " 1\\1\\GINC-NODE\\SP\\RHF\\STO-3G\\H2\\USER\\29-Nov-2026\\0\\\\#p hf/sto-3g\\\\title\\\\0,1\\H,0,0.,0.,0.\\H,0,0.,0.,0.74\\\\\n"
        " Version=ES64L-G16RevC.01\\HF=-1.1167\\RMSD=1.0e-09\\\\@\n";
    pg_val *e = pg_archive_entry(a, entry + 1, strlen(entry) - 1);
    ASSERT_TRUE(e != NULL);
    ASSERT_TRUE(!pg_archive_entry(a, entry + 1, 40));
}

static void t_g16codes(pg_arena *a) {
    pg_val *r;
    r = PARSE(pg_fmt(a, "Initial command:\n%s\n", " FileIO operation on non-existent file."));
    ASSERT_STR(STRAT(r, "status.state"), "failed");
    ASSERT_STR(STRAT(r, "jobs.0.errors.0.code"), "gaussian.error.missing-file");
    r = PARSE(pg_fmt(a, "Initial command:\n%s\n", " QPErr --- A syntax error was detected in the input line."));
    ASSERT_STR(STRAT(r, "status.state"), "failed");
    ASSERT_STR(STRAT(r, "jobs.0.errors.0.code"), "gaussian.error.route-syntax");
    r = PARSE(pg_fmt(a, "Initial command:\n%s\n", "The combination of multiplicity 1 and     1 electrons is impossible."));
    ASSERT_STR(STRAT(r, "status.state"), "failed");
    ASSERT_STR(STRAT(r, "jobs.0.errors.0.code"), "gaussian.error.electron-multiplicity");
    ASSERT_STR(STRAT(r, "jobs.0.errors.0.message"), "The combination of multiplicity 1 and 1 electrons is impossible.");
}

static void t_link1_steps(pg_arena *a) {
    /* Link1 without #P (no Initial command:) */
    static const char nop[] =
        " Entering Link 1 = /usr/bin/g16 PID= 1.\n"
        " ----\n # HF/STO-3G Opt\n ----\n"
        " SCF Done:  E(RHF) =  -1.1167  A.U. after 3 cycles\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:00 2026.\n"
        " Link1:  Proceeding to internal job step number  2.\n"
        " ----\n # HF/STO-3G Freq\n ----\n"
        " SCF Done:  E(RHF) =  -1.1168  A.U. after 2 cycles\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:01 2026.\n";
    pg_val *r = PARSE(nop);
    ASSERT_EQ(LENAT(r, "jobs"), 2);
    ASSERT_STR(STRAT(r, "status.state"), "complete");
    ASSERT_NEAR(NUMAT(r, "jobs.0.scf_history.0.energy"), -1.1167, 1e-6);
    ASSERT_NEAR(NUMAT(r, "jobs.1.scf_history.0.energy"), -1.1168, 1e-6);

    /* Link1 with #P (both Link1: and Initial command: for step 2 must deduplicate) */
    static const char withp[] =
        " Initial command:\n /g16/l1.exe\n ----\n #P HF/STO-3G\n ----\n"
        " SCF Done:  E(RHF) =  -1.1000  A.U. after 3 cycles\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:00 2026.\n"
        " Link1:  Proceeding to internal job step number  2.\n"
        " Initial command:\n /g16/l1.exe\n ----\n #P HF/STO-3G\n ----\n"
        " SCF Done:  E(RHF) =  -1.2000  A.U. after 4 cycles\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:01 2026.\n";
    r = PARSE(withp);
    ASSERT_EQ(LENAT(r, "jobs"), 2);
    ASSERT_STR(STRAT(r, "status.state"), "complete");
    ASSERT_NEAR(NUMAT(r, "jobs.0.scf_history.0.energy"), -1.1000, 1e-6);
    ASSERT_NEAR(NUMAT(r, "jobs.1.scf_history.0.energy"), -1.2000, 1e-6);
}

static void t_bsse_ccsd(pg_arena *a) {
    static const char bsse[] =
        " Initial command:\n ----\n #P HF/STO-3G Counterpoise=2\n ----\n"
        " Counterpoise corrected energy =    -5.615836087709\n"
        " BSSE energy                   =     0.000000758735\n"
        " SCF Done:  E(RHF) =   -5.6158360877     A.U. after    3 cycles\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:00 2026.\n";
    pg_val *r = PARSE(bsse);
    ASSERT_EQ(LENAT(r, "jobs.0.energies"), 3);
    ASSERT_STR(STRAT(r, "jobs.0.energies.0.label"), "Counterpoise corrected energy");
    ASSERT_STR(STRAT(r, "jobs.0.energies.0.kind"), "total");
    ASSERT_NEAR(NUMAT(r, "jobs.0.energies.0.energy"), -5.615836087709, 1e-9);
    ASSERT_STR(STRAT(r, "jobs.0.energies.1.label"), "BSSE energy");
    ASSERT_STR(STRAT(r, "jobs.0.energies.1.kind"), "correction");
    ASSERT_NEAR(NUMAT(r, "jobs.0.energies.1.energy"), 0.000000758735, 1e-12);

    static const char cc[] =
        " Initial command:\n ----\n #P CCSD(T)/STO-3G\n ----\n"
        " SCF Done:  E(RHF) =  -74.9630316918     A.U. after    6 cycles\n"
        " E2 =   -0.0353943692 EUMP2 =     -74.9984260609\n"
        " DE(Corr)=  -0.04933796  E(RCCSD) =  -75.0120000000\n"
        " CCSD(T)=     -75.0123696553\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:00 2026.\n";
    r = PARSE(cc);
    ASSERT_EQ(LENAT(r, "jobs.0.energies"), 6);
    ASSERT_STR(STRAT(r, "jobs.0.energies.1.label"), "EUMP2");
    ASSERT_STR(STRAT(r, "jobs.0.energies.3.label"), "RCCSD");
    ASSERT_NEAR(NUMAT(r, "jobs.0.energies.3.energy"), -75.012, 1e-6);
    ASSERT_STR(STRAT(r, "jobs.0.energies.4.label"), "DE(Corr)");
    ASSERT_STR(STRAT(r, "jobs.0.energies.5.label"), "CCSD(T)");
}

static void t_nmr_pcm(pg_arena *a) {
    static const char txt[] =
        " Initial command:\n ----\n #P HF/STO-3G NMR SCRF=(PCM,Solvent=Water)\n ----\n"
        " Polarizable Continuum Model (PCM)\n"
        " Solvent              : Water, Eps=  78.355300 Eps(inf)=   1.777849\n"
        " Cavitation energy (kcal/mol) =   5.12\n"
        " Dispersion energy (kcal/mol) =  -2.34\n"
        "     1  O    Isotropic =   320.1234   Anisotropy =    45.6789\n"
        "   XX=   300.0000   YX=     1.0000   ZX=     2.0000\n"
        "   XY=     3.0000   YY=   320.0000   ZY=     4.0000\n"
        "   XZ=     5.0000   YZ=     6.0000   ZZ=   340.3702\n"
        "   Eigenvalues:   295.0000   320.0000   345.3702\n"
        "     2  H    Isotropic =    31.5000   Anisotropy =     8.2500\n"
        " Normal termination of Gaussian 16 at Fri Dec  4 12:00:00 2026.\n";
    pg_val *r = PARSE(txt);
    ASSERT_EQ(LENAT(r, "jobs.0.nmr"), 2);
    ASSERT_TRUE(pg_b(pg_path(r, "jobs.0.nmr.0.complete")));
    pg_val *tn = pg_path(r, "jobs.0.nmr.0.tensor");
    ASSERT_TRUE(tn != NULL && tn->t == PG_VEC && tn->n == 9);
    ASSERT_NEAR(tn->u.f[0], 300.0, 1e-4);
    ASSERT_NEAR(tn->u.f[8], 340.3702, 1e-4);
    ASSERT_TRUE(!pg_b(pg_path(r, "jobs.0.nmr.1.complete")));
    ASSERT_TRUE(pg_b(pg_path(r, "jobs.0.solvent.pcm")));
    ASSERT_STR(STRAT(r, "jobs.0.solvent.parameters.0.solvent"), "Water");
    ASSERT_EQ(LENAT(r, "jobs.0.solvent.contributions"), 2);
}

static void t_public_helpers(pg_arena *a) {
    pg_val *j = pg_parse_job(a, _log, strlen(_log));
    ASSERT_TRUE(j != NULL && pg_b(pg_get(j, "normal_termination")));
    ASSERT_TRUE(pg_memfind("hello world", 11, "world") != NULL);
    ASSERT_TRUE(pg_starts((pg_span){"abcdef", 6}, "abc"));
    ASSERT_TRUE(pg_eq((pg_span){"abc", 3}, "abc"));
    ASSERT_TRUE(pg_ieq("AbC", "abc"));
    char buf[] = "AbCd";
    pg_lower(buf);
    ASSERT_STR(buf, "abcd");
    unsigned char first[32]; int ws = 0;
    const pg_re *re = pg_rx("([0-9]+)", 0);
    ASSERT_TRUE(re != NULL && pg_re_first(re, first, &ws));
    pg_val *o = pg_obj(a), *o2 = pg_obj(a);
    pg_add(a, o, "k", pg_null(a));
    pg_add(a, o2, "k2", pg_int(a, 7));
    pg_merge(a, o, o2);
    ASSERT_EQ(pg_i(pg_get(o, "k2")), 7);
}


static void t_lotus(pg_arena *a) {
    const char *txt =
        " Entering Link 1\n"
        " #p DD-SVWN/STO-3G Pop=(Dielectric,Boys)\n"
        " --------------------------------------\n"
        " SCF Done:  E(RDD-SVWN) =  -75.0878464462     A.U. after    8 cycles\n"
        " Dielectric-Dependent Hybrid (DD-SVWN) Summary:\n"
        "   Outer iterations               =            4 (Converged: Yes)\n"
        "   Molecular volume               =     123.4567 Bohr**3\n"
        "   Dielectric constant (RPA)      =     2.345670\n"
        "   Dielectric constant (SOS, q=0) =     2.341230\n"
        "   Range-separation omega         =     0.330000 Bohr**-1\n"
        "   Short-range HF exchange        =     0.250000\n"
        "   Long-range HF exchange         =     0.426320\n"
        " Static Dielectric Function (RPA, q = 0.001 Bohr**-1):\n"
        "   Molecular volume               =    123.45670 Bohr**3\n"
        "   Dielectric constant (RPA)      =     2.345670\n"
        "   Dielectric constant (SOS, q=0) =     2.341230\n"
        " Atomic Dielectric Contributions:\n"
        "    1  O      3.10000\n"
        "    2  H      1.96850\n"
        "    3  H      1.96850\n"
        " Foster-Boys Orbital Localization:\n"
        "   Occupied orbitals              =            5\n"
        "   Jacobi sweeps                  =            6\n"
        "   Localization spread            =     4.123456 Bohr**2\n"
        "   LMO    1: LP/CR ( O1)\n"
        "   LMO    2: BD ( O1 -  H2)\n"
        " Normal termination of Gaussian 16 at Sat Dec  5 12:00:00 2026.\n";
    pg_val *r = PARSE(txt);
    ASSERT_STR(STRAT(r, "jobs.0.dielectric.ddh.method"), "DD-SVWN");
    ASSERT_EQ(pg_i(pg_path(r, "jobs.0.dielectric.ddh.outer_iters")), 4);
    ASSERT_TRUE(pg_b(pg_path(r, "jobs.0.dielectric.ddh.converged")));
    ASSERT_NEAR(pg_f(pg_path(r, "jobs.0.dielectric.eps_inf")), 2.345670, 1e-6);
    ASSERT_NEAR(pg_f(pg_path(r, "jobs.0.dielectric.eps_sos")), 2.341230, 1e-6);
    ASSERT_EQ(LENAT(r, "jobs.0.dielectric.atoms"), 3);
    ASSERT_STR(STRAT(r, "jobs.0.dielectric.atoms.0.element"), "O");
    ASSERT_EQ(pg_i(pg_path(r, "jobs.0.boys.nocc")), 5);
    ASSERT_EQ(pg_i(pg_path(r, "jobs.0.boys.sweeps")), 6);
    ASSERT_NEAR(pg_f(pg_path(r, "jobs.0.boys.spread")), 4.123456, 1e-6);
    ASSERT_EQ(LENAT(r, "jobs.0.boys.orbitals"), 2);
    ASSERT_STR(STRAT(r, "jobs.0.boys.orbitals.1.kind"), "Bond");
}

static void t_accuracy_edge_cases(pg_arena *a) {
    /* 1. D/d scientific exponents, negative-column concatenation in eigenvalues, and zero-regex opt checks */
    const char *txt =
        " Entering Link 1\n"
        " #p MP2/6-31G(d) Opt\n"
        " -------------------\n"
        " SCF Done:  E(RHF) =  -154.8661106888     A.U. after   11 cycles\n"
        " E2 =    -0.23456789012345d+00 EUMP2 =    -0.15510067857891D+03\n"
        " Population analysis using the SCF Density.\n"
        " Alpha  occ. eigenvalues -- -100.12345-100.56789-100.90123 -10.12345\n"
        " Alpha virt. eigenvalues --    0.12345   0.56789\n"
        " Step number   1 out of a maximum of   20\n"
        "         Item               Value     Threshold  Converged?\n"
        " Maximum Force            0.000012     0.000450     YES\n"
        " RMS     Force            0.000004     0.000300     YES\n"
        " Maximum Displacement     0.000123     0.001800     YES\n"
        " RMS     Displacement     0.000045     0.001200     YES\n"
        " Optimization completed.\n"
        "    -- Stationary point found.\n"
        " Normal termination of Gaussian 16 at Sat Dec  5 12:00:00 2026.\n";
    pg_val *r = PARSE(txt);
    ASSERT_TRUE(pg_b(pg_path(r, "jobs.0.normal_termination")));
    ASSERT_EQ(LENAT(r, "jobs.0.errors"), 0);
    /* Verify concatenated negative eigenvalues split cleanly */
    pg_val *occ = pg_path(r, "jobs.0.orbital_data.orbitals.0.occupied");
    ASSERT_TRUE(occ && occ->t == PG_VEC && pg_len(occ) == 4);
    ASSERT_NEAR(occ->u.f[0], -100.12345, 1e-9);
    ASSERT_NEAR(occ->u.f[1], -100.56789, 1e-9);
    ASSERT_NEAR(occ->u.f[2], -100.90123, 1e-9);
    ASSERT_NEAR(occ->u.f[3], -10.12345, 1e-9);
    /* Verify D/d scientific exponents to full double precision */
    int found_mp2 = 0, found_e2 = 0;
    pg_val *ens = pg_path(r, "jobs.0.energies");
    for (size_t i = 0; i < pg_len(ens); i++) {
        const char *k = pg_s(pg_get(pg_at(ens, i), "label"));
        double v = pg_f(pg_get(pg_at(ens, i), "energy"));
        if (k && !strcasecmp(k, "eump2")) { ASSERT_NEAR(v, -155.10067857891, 1e-11); found_mp2 = 1; }
        if (k && !strcasecmp(k, "e2")) { ASSERT_NEAR(v, -0.23456789012345, 1e-12); found_e2 = 1; }
    }
    ASSERT_TRUE(found_mp2 && found_e2);
    /* Verify zero-regex convergence check hyphenated identifiers */
    pg_val *chk = pg_path(r, "jobs.0.optimization_history.0.checks");
    ASSERT_TRUE(chk && chk->t == PG_ARR && pg_len(chk) == 4);
    ASSERT_STR(STRAT(chk, "0.criterion"), "maximum-force");
    ASSERT_NEAR(pg_f(pg_path(chk, "0.value")), 0.000012, 1e-9);
    ASSERT_TRUE(pg_b(pg_path(chk, "0.passed")));
    ASSERT_STR(STRAT(chk, "3.criterion"), "rms-displacement");
    ASSERT_NEAR(pg_f(pg_path(chk, "3.threshold")), 0.001200, 1e-9);

    /* 2. Error detection through pg_doc_scan (including Maximum number of corrector steps exceeded) */
    const char *err_txt =
        " Entering Link 1\n"
        " #p B3LYP/6-31G IRC\n"
        " -------------------\n"
        " Maximum number of corrector steps exceeded.\n"
        " FormBX had a problem.\n"
        " Error termination via Lnk1e in /g16/l123.exe at Sat Dec  5 12:00:00 2026.\n";
    pg_val *re = PARSE(err_txt);
    ASSERT_TRUE(!pg_b(pg_path(re, "jobs.0.normal_termination")));
    ASSERT_TRUE(LENAT(re, "jobs.0.errors") >= 2);
    int has_irc_corr = 0, has_formbx = 0;
    pg_val *errs = pg_path(re, "jobs.0.errors");
    for (size_t i = 0; i < pg_len(errs); i++) {
        const char *c = pg_s(pg_get(pg_at(errs, i), "code"));
        if (c && strstr(c, "irc-corrector-steps")) has_irc_corr = 1;
        if (c && strstr(c, "internal-coordinate-formbx")) has_formbx = 1;
    }
    ASSERT_TRUE(has_irc_corr && has_formbx);

    /* 3. SIMD pg_rfind boundary cases (len > 128, start, end, repeated, absent) */
    char buf[256];
    memset(buf, 'a', sizeof(buf));
    memcpy(buf, "NEEDLE", 6);
    memcpy(buf + 130, "NEEDLE", 6);
    memcpy(buf + 250, "NEEDLE", 6);
    ASSERT_EQ(pg_rfind(buf, 256, "NEEDLE") - buf, 250);
    ASSERT_EQ(pg_rfind(buf, 250, "NEEDLE") - buf, 130);
    ASSERT_EQ(pg_rfind(buf, 130, "NEEDLE") - buf, 0);
    ASSERT_TRUE(pg_rfind(buf, 256, "ABSENT") == NULL);
    ASSERT_TRUE(pg_rfind("abc", 3, "abcd") == NULL);
}

int main(void) {
    pg_arena *a = pg_arena_new();
    t_job(a);
    t_g16codes(a);
    t_states(a);
    t_linked(a);
    t_link1_steps(a);
    t_bsse_ccsd(a);
    t_nmr_pcm(a);
    t_lotus(a);
    t_accuracy_edge_cases(a);
    t_public_helpers(a);
    t_truncated(a);
    t_lines(a);
    t_archive(a);
    pg_arena_free(a);
    return TEST_END();
}
