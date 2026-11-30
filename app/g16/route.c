/* The route section: methods, basis sets, job types and their options. */
#include "parse.h"
#include <ctype.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static const struct {
    const char *name;
    gjf_func func;
} METHODS[] = {
    { "hf", GJF_HF },
    { "svwn", GJF_SVWN5 },
    { "svwn5", GJF_SVWN5 },
    { "pbepbe", GJF_PBE },
    { "pbe", GJF_PBE },
    { "blyp", GJF_BLYP },
    { "bp86", GJF_BP86 },
    { "olyp", GJF_OLYP },
    { "pw91pw91", GJF_PW91 },
    { "b3lyp", GJF_B3LYP },
    { "pbe1pbe", GJF_PBE0 },
    { "pbe0", GJF_PBE0 },
    { "b3pw91", GJF_B3PW91 },
    { "b3p86", GJF_B3P86 },
    { "o3lyp", GJF_O3LYP },
    { "bhandhlyp", GJF_BHANDHLYP },
    { "cam-b3lyp", GJF_CAM_B3LYP },
    { "camb3lyp", GJF_CAM_B3LYP },
    { "wb97xd", GJF_WB97XD },
    { "wb97x-d", GJF_WB97XD },
    { "b2plyp", GJF_B2PLYP },
    { "b2plypd3", GJF_B2PLYPD3 },
    { "mp2", GJF_MP2 },
    { "mp3", GJF_MP3 },
    { "mp4", GJF_MP4 },
    { "mp4(sdq)", GJF_MP4SDQ },
    { "mp4sdq", GJF_MP4SDQ },
    { "cisd", GJF_CISD },
    { "qcisd", GJF_QCISD },
    { "qcisd(t)", GJF_QCISDT },
    { "eomccsd", GJF_EOMCCSD },
    { "eom-ccsd", GJF_EOMCCSD },
    { "sac-ci", GJF_SACCI },
    { "sacci", GJF_SACCI },
    { "g3", GJF_G3 },
    { "g4", GJF_G4 },
    { "cbs-qb3", GJF_CBSQB3 },
    { "cbsqb3", GJF_CBSQB3 },
    { "w1u", GJF_W1U },
    { "ccsd", GJF_CCSD },
    { "ccsd(t)", GJF_CCSDT },
    { "casscf", GJF_CASSCF },
    { "mrci", GJF_MRCI },
    { "bhahlyp", GJF_BHANDHLYP },
    { "tpss", GJF_TPSS },
    { "scan", GJF_SCAN },
    { "m06l", GJF_M06L },
    { "tpssh", GJF_TPSSH },
    { "m06", GJF_M06 },
    { "m062x", GJF_M062X },
    { "m06-2x", GJF_M062X },
    { "pm7", GJF_PM7 },
    { "pm6", GJF_PM6 },
    { "am1", GJF_AM1 },
    { "mndo", GJF_MNDO },
    { "pm3", GJF_PM3 },
    { "zindo", GJF_ZINDO },
    { "indo", GJF_INDO },
    { "cndo", GJF_CNDO },
    { "dftb", GJF_DFTB },
    { "scc-dftb", GJF_DFTB },
};

static const struct {
    const char *name, *basis, *label;
} BASES[] = {
    { "sto-3g", "sto3g", "STO-3G" },
    { "def2svp", "def2svp", "def2SVP" },
    { "def2-svp", "def2svp", "Def2SVP" },
    { "6-31g*", "631gs", "6-31G(d)" },
    { "6-31g(d)", "631gs", "6-31G(d)" },
    { "6-31g**", "631gss", "6-31G(d,p)" },
    { "sto-2g", "sto2g", "STO-2G" },
    { "sto2g", "sto2g", "STO-2G" },
    { "sto-4g", "sto4g", "STO-4G" },
    { "sto4g", "sto4g", "STO-4G" },
    { "sto-6g", "sto6g", "STO-6G" },
    { "sto6g", "sto6g", "STO-6G" },
    { "3-21g", "321g", "3-21G" },
    { "321g", "321g", "3-21G" },
    { "6-31g", "631g", "6-31G" },
    { "631g", "631g", "6-31G" },
    { "6-31+g", "631pg", "6-31+G" },
    { "6-31+g*", "631pgs", "6-31+G(d)" },
    { "6-31+g(d)", "631pgs", "6-31+G(d)" },
    { "6-31+g**", "631pgss", "6-31+G(d,p)" },
    { "6-31+g(d,p)", "631pgss", "6-31+G(d,p)" },
    { "6-31++g**", "631ppgss", "6-31++G(d,p)" },
    { "6-31++g(d,p)", "631ppgss", "6-31++G(d,p)" },
    { "6-311g", "6311g", "6-311G" },
    { "6-311g*", "6311gs", "6-311G(d)" },
    { "6-311g(d)", "6311gs", "6-311G(d)" },
    { "6-311g**", "6311gss", "6-311G(d,p)" },
    { "6-311g(d,p)", "6311gss", "6-311G(d,p)" },
    { "6-311+g*", "6311pgs", "6-311+G(d)" },
    { "6-311+g(d)", "6311pgs", "6-311+G(d)" },
    { "6-311+g**", "6311pgss", "6-311+G(d,p)" },
    { "6-311+g(d,p)", "6311pgss", "6-311+G(d,p)" },
    { "6-311++g**", "6311ppgss", "6-311++G(d,p)" },
    { "6-311++g(d,p)", "6311ppgss", "6-311++G(d,p)" },
    { "6-311++g(2d,2p)", "6311ppg2d2p", "6-311++G(2d,2p)" },
    { "def2-svpd", "def2svpd", "Def2SVPD" },
    { "def2svpd", "def2svpd", "Def2SVPD" },
    { "def2-tzvp", "def2tzvp", "Def2TZVP" },
    { "def2tzvp", "def2tzvp", "Def2TZVP" },
    { "def2-tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2tzvpd", "def2tzvpd", "Def2TZVPD" },
    { "def2-tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2tzvpp", "def2tzvpp", "Def2TZVPP" },
    { "def2-tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2tzvppd", "def2tzvppd", "Def2TZVPPD" },
    { "def2-qzvp", "def2qzvp", "Def2QZVP" },
    { "def2qzvp", "def2qzvp", "Def2QZVP" },
    { "def2-qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2qzvpp", "def2qzvpp", "Def2QZVPP" },
    { "def2-qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "def2qzvpd", "def2qzvpd", "Def2QZVPD" },
    { "cc-pvdz", "ccpvdz", "cc-pVDZ" },
    { "ccpvdz", "ccpvdz", "cc-pVDZ" },
    { "cc-pvtz", "ccpvtz", "cc-pVTZ" },
    { "ccpvtz", "ccpvtz", "cc-pVTZ" },
    { "aug-cc-pvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "augccpvdz", "augccpvdz", "aug-cc-pVDZ" },
    { "aug-cc-pvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "augccpvtz", "augccpvtz", "aug-cc-pVTZ" },
    { "cc-pvqz", "ccpvqz", "cc-pVQZ" },
    { "ccpvqz", "ccpvqz", "cc-pVQZ" },
    { "aug-cc-pvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "augccpvqz", "augccpvqz", "aug-cc-pVQZ" },
    { "6-31g(d,p)", "631gss", "6-31G(d,p)" },
    { "sdd", "sdd", "SDD" },
    { "lanl2dz", "lanl2dz", "LANL2DZ" },
    { "gen", "gen", "Gen" },
    { "genecp", "gen", "GenECP" },
};

const char *gjf_basis_key(const char *name) {
    for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
        if (!strcasecmp(name, BASES[i].name))
            return BASES[i].basis;
    return NULL;
}

/* what the route has named so far */
typedef struct {
    int method, basis, sp, force, opt, stab, irc, scan, bomd, admp, polar, td, tda, cis, nstates, spin, root, pure, cart, nosymm, freq;
    int full;
} route_t;

/* the value of "maxcycle=n" */
static int cycle_limit(gjf_rd *rd, const char *opt, int *out) {
    const char *eq = strchr(opt, '=');
    if (!eq || !gjf_int(eq + 1, out) || *out < 1)
        return gjf_fail(rd, "MaxCycle needs a positive number: %s", opt);
    return 0;
}

/* Restart and MaxCycle are honored. Keywords that change only the path are accepted; anything that would change the result
 * is an error. */
static int opt_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    static const char *const PATH[] = { "gdiis", "gediis", "rfo", "noeigentest",
        "cartesian", "redundant", NULL };
    static const char *const LIMIT[] = { "maxcycle", "maxcycles", NULL };
    char key[TOK_CAP];
    int mr = 0, gb = 0, sec = 0;
    for (int i = 0; i < nopt; i++) {
        gjf_key(opt[i], key, sizeof(key));
        if (!strcasecmp(opt[i], "restart")) {
            job->opt_restart = 1;
        } else if (!strcasecmp(opt[i], "ts") || !strcasecmp(opt[i], "saddle")) {
            job->opt_ts = 1; /* a bare saddle is first order */
        } else if (!strncasecmp(opt[i], "saddle=", 7)) {
            int n = 0;
            if (!gjf_int(opt[i] + 7, &n) || n != 1)
                return gjf_fail(rd, "only a first-order saddle is supported: %s", opt[i]);
            job->opt_ts = 1;
        } else if (!strcasecmp(opt[i], "conical") || !strcasecmp(opt[i], "ci") || !strcasecmp(opt[i], "avoided")) {
            job->opt_conical = 1;
        } else if (!strcasecmp(opt[i], "qst2")) {
            job->opt_ts = 2;
        } else if (!strcasecmp(opt[i], "qst3")) {
            job->opt_ts = 3;
        } else if (!strcasecmp(opt[i], "modredundant")) {
            job->scan_mode = 2;
            mr = 1;
        } else if (!strcasecmp(opt[i], "addgic") || !strcasecmp(opt[i], "readallgic")) {
            sec = 1;
        } else if (!strcasecmp(opt[i], "gic") || !strcasecmp(opt[i], "gicold") || !strcasecmp(opt[i], "nogic")) {
            gb = 1;
        } else if (!strcasecmp(opt[i], "calcfc")) {
            if (job->opt_calcfc < 1)
                job->opt_calcfc = 1;
        } else if (!strcasecmp(opt[i], "calcall")) {
            job->opt_calcfc = 2;
        } else if (!strncasecmp(key, "maxstep", 7)) {
            const char *eq = strchr(opt[i], '=');
            int ns = 0;
            if (!eq || !gjf_int(eq + 1, &ns) || ns < 1)
                return gjf_fail(rd, "Opt MaxStep needs a positive number: %s", opt[i]);
            job->opt_maxstep = (double)ns * 0.01;
        } else if (!strncasecmp(opt[i], "updatemethod=", 13)) {
            const char *v = opt[i] + 13;
            /* the engine updates BFGS for minima and Bofill for saddles; naming that is a no-op */
            if (!strcasecmp(v, "bfgs") || !strcasecmp(v, "bofill"))
                continue;
            return gjf_fail(rd, "unsupported Opt UpdateMethod (only BFGS/Bofill match the engine): %s", opt[i]);
        } else if (gjf_listed(key, LIMIT)) {
            if (cycle_limit(rd, opt[i], &job->opt_maxit))
                return -1;
        } else if (!gjf_listed(key, PATH)) {
            return gjf_fail(rd, "unsupported Opt option: %s", opt[i]);
        }
    }
    if (mr && sec)
        return gjf_fail(rd, "use Opt=(ModRedundant,GIC), not ModRedundant with AddGIC/ReadAllGIC");
    if (sec || (mr && gb))
        job->gic = 2;
    else if (gb && !job->gic)
        job->gic = 1;
    if (job->gic == 2)
        job->scan_mode = 2;
    return 0;
}

static int scf_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    /* the solver is adaptive: these name recipes or caps it already honors, never a different result */
    static const char *const PATH[] = { "xqc", "yqc", "qc", "diis", "nodiis", "cdiis",
        "direct", "fermi", "nofermi", "tightintegrals", "damp", "nodamp",
        "sd", "ssd", "dm", "fulllinear", "finaliteration",
        "nofinaliteration", "incfock", "noincfock", "fulldiagonalization", "fdiag",
        "savekpoint", "nosavekpoint", "big", "pdiag", "pass", "nopass",
        "tightlineq", "verytightlineq", "vtl", "incore", "noincore", "conventional",
        "nodirect", "varacc", "novaracc", "varint", "novarint", "fsymm", "focksymm",
        "intrep", "save", "nosave", NULL };
    static const char *const LIMIT[] = { "maxcycle", "maxcycles", NULL };
    char key[TOK_CAP];
    for (int i = 0; i < nopt; i++) {
        gjf_key(opt[i], key, sizeof(key));
        if (!strcasecmp(opt[i], "qc")) {
            job->scf_qc = 2;
        } else if (!strcasecmp(opt[i], "xqc") || !strcasecmp(opt[i], "yqc")) {
            job->scf_qc = 1;
        } else if (!strcasecmp(key, "fermi")) {
            double fv = 0.005;
            if (strchr(opt[i], '='))
                gjf_num(strchr(opt[i], '=') + 1, &fv);
            job->scf_fermi = fv;
        } else if (!strcasecmp(opt[i], "tight")) {
            job->tight = 1;
        } else if (!strcasecmp(key, "conver")) {
            int nc = 0;
            if (!gjf_int(opt[i] + 7, &nc) || nc < 1 || nc > 14)
                return gjf_fail(rd, "SCF Conver needs 1 to 14: %s", opt[i]);
            if (nc >= 6)
                job->tight = 1; /* the tightest threshold available */
            else
                job->scf_conv = pow(10.0, -(double)nc);
        } else if (!strcasecmp(opt[i], "nosymm")) {
            job->nosymm = 1; /* lift orbital symmetry constraints */
        } else if (!strcasecmp(opt[i], "symm") || !strcasecmp(opt[i], "noidsymm") || !strcasecmp(opt[i], "nodsymm")) {
            /* defaults: symmetry retained, densities never symmetrized */
        } else if (!strcasecmp(key, "ndamp") || !strcasecmp(key, "maxconventional") || !strcasecmp(key, "maxconventionalcycles") || !strcasecmp(key, "maxnr") || !strcasecmp(key, "pseudodiagonalization") || !strcasecmp(key, "pdiag") || !strcasecmp(key, "vshift")) { /* the adaptive solver carries these caps itself */

        } else if (!strcasecmp(opt[i], "verytight")) {
            job->tight = 1; /* the tightest threshold available */
        } else if (gjf_listed(key, LIMIT)) {
            if (cycle_limit(rd, opt[i], &job->scf_maxit))
                return -1;
        } else if (!gjf_listed(key, PATH)) {
            return gjf_fail(rd, "unsupported SCF option: %s", opt[i]);
        }
    }
    return 0;
}

static int freq_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    int cubic = 0;
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "analytic"))
            continue; /* the engine is always analytic */
        else if (!strcasecmp(opt[i], "diagfull"))
            continue; /* the engine always reports the lowest frequencies */
        else if (!strcasecmp(opt[i], "cubic"))
            cubic = 1; /* third derivatives feed the engine VPT2; live G16 (205785) rejects Cubic=<value> and any Quartic on the route line */
        else if (!strcasecmp(opt[i], "raman"))
            job->raman = 1;
        else if (!strcasecmp(opt[i], "vcd"))
            job->prop_flags |= 4;
        else if (!strcasecmp(opt[i], "roa"))
            job->prop_flags |= 8;
        else if (!strcasecmp(opt[i], "noraman"))
            job->raman = -1;
        else if (!strcasecmp(opt[i], "readisotopes") || !strcasecmp(opt[i], "readiso"))
            job->freq_isotopes = 1;
        else if (!strcasecmp(opt[i], "anharmonic") || !strcasecmp(opt[i], "anharm"))
            job->freq_anharm = 1;
        else if (!strcasecmp(opt[i], "fc"))
            job->freq_fc = 1;
        else if (!strcasecmp(opt[i], "fcht"))
            job->freq_fc = 2;
        else if (!strcasecmp(opt[i], "ht"))
            job->freq_fc = 3;
        else
            return gjf_fail(rd, "unsupported Freq option: %s", opt[i]);
    }
    if (cubic && !job->freq_anharm)
        return gjf_fail(rd, "Freq Cubic needs Anharmonic");
    return 0;
}

/* the value of Temperature= and Pressure= */
static int positive(gjf_rd *rd, const char *tok, const char *val, double *out) {
    char *end = NULL;
    *out = strtod(val, &end);
    if (!*val || *end || !(*out > 0.0) || !isfinite(*out))
        return gjf_fail(rd, "a positive number is needed: %s", tok);
    return 0;
}

/* SCRF=(model,Solvent=name): IEFPCM or CPCM in water unless named; names may hold commas, as n,n-DiMethylFormamide */
static int scrf_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    char name[2 * TOK_CAP] = "water";
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "pcm") || !strcasecmp(opt[i], "iefpcm")) {
            job->cpcm = 0;
        } else if (!strcasecmp(opt[i], "cpcm")) {
            job->cpcm = 1;
        } else if (!strcasecmp(opt[i], "smd")) {
            job->smd = 1, job->cpcm = 0;
        } else if (!strcasecmp(opt[i], "externaliteration")) {
            job->scrf_mode = 1;
        } else if (!strcasecmp(opt[i], "scipcm")) {
            job->scrf_mode = 2;
        } else if (!strcasecmp(opt[i], "ipcm")) {
            job->scrf_mode = 3;
        } else if (!strcasecmp(opt[i], "onsager")) {
            job->scrf_mode = 4;
        } else if (!strcasecmp(opt[i], "cosmors")) {
            job->scrf_mode = 5, job->cpcm = 1;
        } else if (!strncasecmp(opt[i], "solvent=", 8)) {
            snprintf(name, sizeof(name), "%s", opt[i] + 8);
            /* a name such as 1,2-DiChloroEthane was split at its comma */
            while (!gjf_solvent_find(name) && i + 1 < nopt) {
                const size_t len = strlen(name);
                snprintf(name + len, sizeof(name) - len, ",%s", opt[++i]);
            }
        } else {
            return gjf_fail(rd, "unsupported SCRF option: %s", opt[i]);
        }
    }
    job->solvent = gjf_solvent_find(name);
    if (!job->solvent)
        return gjf_fail(rd, "unknown solvent: %s", name);
    return 0;
}

static int geom_opts(gjf_rd *rd, gjf_job *job, char opt[][TOK_CAP], int nopt) {
    for (int i = 0; i < nopt; i++) {
        if (!strcasecmp(opt[i], "allcheck"))
            job->geom = GJF_GEOM_ALL;
        else if (!strcasecmp(opt[i], "check") || !strcasecmp(opt[i], "checkpoint"))
            job->geom = job->geom == GJF_GEOM_ALL ? GJF_GEOM_ALL : GJF_GEOM_CHECK;
        else if (!strcasecmp(opt[i], "connectivity"))
            job->connectivity = 1;
        else if (!strcasecmp(opt[i], "gic") || !strcasecmp(opt[i], "gicold") || !strcasecmp(opt[i], "nogic") || !strcasecmp(opt[i], "defaultgic") || !strcasecmp(opt[i], "defaultnogic") || !strcasecmp(opt[i], "norotors")) {
            if (!job->gic)
                job->gic = 1; /* automatic GICs match the default coordinates */
        } else if (!strcasecmp(opt[i], "addgic") || !strcasecmp(opt[i], "readallgic"))
            job->gic = 2; /* a GIC input section follows the molecule */
        else if (!strcasecmp(opt[i], "rotors"))
            return gjf_fail(rd, "fragment rotation GICs are not supported: %s", opt[i]);
        else
            return gjf_fail(rd, "unsupported Geom option: %s", opt[i]);
    }
    return 0;
}

/* TD, TDA and CIS options */
static int exc_opts(gjf_rd *rd, const char *key, char opt[][TOK_CAP], int nopt, gjf_job *job, route_t *r) {
    for (int i = 0; i < nopt; i++) {
        if (!strncasecmp(opt[i], "nstates=", 8)) {
            if (!gjf_int(opt[i] + 8, &r->nstates) || r->nstates < 1)
                return gjf_fail(rd, "%s: NStates must be positive", key);
        } else if (!strcasecmp(opt[i], "triplets") || !strcasecmp(opt[i], "triplet")) {
            r->spin = 1;
        } else if (!strcasecmp(opt[i], "50-50")) {
            r->spin = 2;
        } else if (!strncasecmp(opt[i], "root=", 5)) {
            if (!gjf_int(opt[i] + 5, &r->root) || r->root < 1)
                return gjf_fail(rd, "%s: Root must be positive", key);
        } else if (!strcasecmp(opt[i], "full") || !strcasecmp(opt[i], "fc")) {
            r->full = !strcasecmp(opt[i], "full");
        } else if (!strcasecmp(opt[i], "eqsolv")) {
            job->td_eq = 1;
        } else if (!strcasecmp(opt[i], "noneqsolv")) {
            job->td_eq = 0;
        } else if (!strncasecmp(opt[i], "conver=", 7)) {
            int nc = 0;
            /* the fixed residual beats 1e-8 on the energy, so every honest ask is already met */
            if (!gjf_int(opt[i] + 7, &nc) || nc < 1 || nc > 8)
                return gjf_fail(rd, "%s Conver needs 1 to 8: %s", key, opt[i]);
        } else if (!strcasecmp(opt[i], "maxdiag") || !strncasecmp(opt[i], "maxdiag=", 8) || !strcasecmp(opt[i], "demin") || !strncasecmp(opt[i], "demin=", 6) || !strcasecmp(opt[i], "gdemin") || !strncasecmp(opt[i], "gdemin=", 7) || !strcasecmp(opt[i], "ifact") || !strncasecmp(opt[i], "ifact=", 6) || !strcasecmp(opt[i], "whenreduce") || !strncasecmp(opt[i], "whenreduce=", 11)) {
            /* Davidson tuning of an already-converging solver */
        } else if (!strcasecmp(opt[i], "ivoguess") || !strcasecmp(opt[i], "noivoguess") || !strcasecmp(opt[i], "hfivoguess") || !strncasecmp(opt[i], "goccst=", 7) || !strncasecmp(opt[i], "goccend=", 8) || !strncasecmp(opt[i], "gdemin=", 7)) {
            /* initial-guess flavor of an already-converging solver */
        } else if (!strcasecmp(opt[i], "nac") || !strcasecmp(opt[i], "nonadiabaticcoupling")) {
            job->nac = 1;
        } else if (!strcasecmp(opt[i], "nonac") || !strcasecmp(opt[i], "nononadiabaticcoupling")) {
            job->nac = 0;

        } else if (strcasecmp(opt[i], "singlets") && strcasecmp(opt[i], "singlet")) {
            return gjf_fail(rd, "unsupported %s option: %s", key, opt[i]);
        }
    }
    return 0;
}

static int keyword(gjf_rd *rd, const char *tok, gjf_job *job, route_t *r) {
    for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
        if (!strcasecmp(tok, BASES[i].name)) {
            if (r->basis >= 0)
                return gjf_fail(rd, "more than one basis set in the route");
            r->basis = (int)i;
            return 0;
        }
    const int ro = !strncasecmp(tok, "ro", 2);
    const int flag = ro ? -2 : (*tok == 'u' || *tok == 'U' ? 1 : *tok == 'r' || *tok == 'R' ? -1
                                                                                            : 0);
    const char *name = ro ? tok + 2 : flag ? tok + 1
                                           : tok;
    if (r->method < 0 || strcasecmp(tok, "scan"))
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (!strcasecmp(tok, METHODS[i].name) || !strcasecmp(name, METHODS[i].name)) {
                if (r->method >= 0)
                    return gjf_fail(rd, "more than one method in the route");
                r->method = (int)i;
                job->spin_flag = flag;
                return 0;
            }

    /* key, key=value, key=(a,b) or key(a,b) */
    const size_t klen = strcspn(tok, "=(");
    /* one keyword's options may run long (SCF lists do): only single options stay capped */
    char key[TOK_CAP], val[4 * TOK_CAP] = "", opt[MAXTOK][TOK_CAP];
    snprintf(key, sizeof(key), "%.*s", (int)klen, tok);
    const char *rest = tok + klen + (tok[klen] == '=');
    snprintf(val, sizeof(val), "%s", rest);
    size_t vlen = strlen(val);
    if (val[0] == '(' && vlen > 1 && val[vlen - 1] == ')') {
        val[vlen - 1] = '\0';
        memmove(val, val + 1, vlen - 1);
    }
    const int nopt = gjf_split(val, ", ", opt);
    if (nopt < 0)
        return gjf_fail(rd, "malformed options: %s", tok);

    if (!strcasecmp(key, "oniom")) {
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route");
        /* Parse ONIOM(High:Low) or ONIOM(High:Med:Low), optionally followed by =EmbedCharge */
        char inner[TOK_CAP], *rp = strchr(tok, ')');
        if (tok[klen] != '(' || !rp)
            return gjf_fail(rd, "ONIOM needs (High:Low): %s", tok);
        snprintf(inner, sizeof(inner), "%.*s", (int)(rp - (tok + klen + 1)), tok + klen + 1);
        if (rp[1] == '=') {
            if (!strcasecmp(rp + 2, "embedcharge"))
                job->oniom_embed = 1;
            else
                return gjf_fail(rd, "unsupported ONIOM option: %s", rp + 2);
        }
        char layers[MAXTOK][TOK_CAP];
        const int nl = gjf_split(inner, ":", layers);
        if (nl != 2 && nl != 3)
            return gjf_fail(rd, "ONIOM requires 2 or 3 layers: %s", tok);
        job->oniom_layers = nl;
        for (int l = 0; l < nl; l++) {
            char mb[MAXTOK][TOK_CAP];
            const int nm = gjf_split(layers[l], "/", mb);
            if (nm < 1 || nm > 2)
                return gjf_fail(rd, "ONIOM layer needs method[/basis]: %s", layers[l]);
            int mf = -1, bf = 0;
            for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
                if (!strcasecmp(mb[0], METHODS[i].name))
                    mf = (int)i;
            if (mf < 0)
                return gjf_fail(rd, "unknown ONIOM method: %s", mb[0]);
            if (nm == 2) {
                bf = -1;
                for (size_t i = 0; i < sizeof(BASES) / sizeof(BASES[0]); i++)
                    if (!strcasecmp(mb[1], BASES[i].name))
                        bf = (int)i;
                if (bf < 0)
                    return gjf_fail(rd, "unknown ONIOM basis: %s", mb[1]);
            }
            job->oniom_func[l] = METHODS[mf].func;
            job->oniom_basis[l] = BASES[bf].basis;
            if (l == 0)
                r->method = mf, r->basis = bf;
        }
        return 0;
    }
    if (!strcasecmp(key, "td"))
        return r->td = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "tda"))
        return r->tda = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "cis"))
        return r->cis = 1, exc_opts(rd, key, opt, nopt, job, r);
    if (!strcasecmp(key, "field")) {
        for (int i = 0; i < nopt; i++) {
            const char *o = opt[i];
            const char ax = (char)toupper((unsigned char)o[0]);
            int val = 0;
            if ((ax == 'X' || ax == 'Y' || ax == 'Z') && (o[1] == '+' || o[1] == '-') && gjf_int(o + 1, &val))
                job->efield[ax - 'X'] = (double)val * 0.0001;
            else
                return gjf_fail(rd, "unsupported Field option: %s", o);
        }
        return 0;
    }
    if (!strcasecmp(key, "scf"))
        return scf_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "casscf")) {
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route");
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (METHODS[i].func == GJF_CASSCF)
                r->method = (int)i;
        if (nopt != 2 || !gjf_int(opt[0], &job->cas_elec) || !gjf_int(opt[1], &job->cas_orb) || job->cas_elec < 0 || job->cas_orb < 1)
            return gjf_fail(rd, "CASSCF needs (nelec, norb): %s", tok);
        return 0;
    }
    if (!strcasecmp(key, "ccsd(t)")) {
        if (r->method >= 0)
            return gjf_fail(rd, "more than one method in the route");
        for (size_t i = 0; i < sizeof(METHODS) / sizeof(METHODS[0]); i++)
            if (METHODS[i].func == GJF_CCSDT)
                r->method = (int)i;
        return 0;
    }
    if (!strcasecmp(key, "bomd") || !strcasecmp(key, "admp")) {
        if (!strcasecmp(key, "bomd"))
            r->bomd = 1;
        else
            r->admp = 1;
        for (int i = 0; i < nopt; i++) {
            int iv = 0;
            double dv = 0.0;
            if (!strcasecmp(opt[i], "nvt"))
                job->md_nvt = 1;
            else if (!strcasecmp(opt[i], "nve"))
                job->md_nvt = 0;
            else if (!strcasecmp(opt[i], "readvelocity"))
                job->md_readv = 1;
            else if (!strncasecmp(opt[i], "maxpoints=", 10) && gjf_int(opt[i] + 10, &iv) && iv > 0)
                job->md_maxpt = iv;
            else if (!strncasecmp(opt[i], "stepsize=", 9) && gjf_num(opt[i] + 9, &dv) && dv > 0.0)
                job->md_step = dv;
            else if (!strncasecmp(opt[i], "temperature=", 12) && gjf_num(opt[i] + 12, &dv) && dv >= 0.0)
                job->md_temp = dv;
            else if (!strncasecmp(opt[i], "temp=", 5) && gjf_num(opt[i] + 5, &dv) && dv >= 0.0)
                job->md_temp = dv;
            else
                return gjf_fail(rd, "unsupported %s option: %s", key, opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "nac")) {
        job->nac = 1;
        if (!job->exc)
            job->exc = 1;
        return 0;
    }
    if (!strcasecmp(key, "counterpoise")) {
        int nc = 2;
        if (nopt > 0 && (!gjf_int(opt[0], &nc) || nc < 2))
            return gjf_fail(rd, "Counterpoise requires integer >= 2: %s", tok);
        job->counterpoise = nc;
        if (job->frag_count < nc)
            job->frag_count = nc;
        return 0;
    }
    if (!strcasecmp(key, "fragment")) {
        int nf = 2;
        if (nopt > 0 && (!gjf_int(opt[0], &nf) || nf < 1 || nf > 16))
            return gjf_fail(rd, "Fragment requires 1..16: %s", tok);
        job->frag_count = nf;
        return 0;
    }
    if (!strcasecmp(key, "external")) {
        snprintf(job->external_cmd, sizeof(job->external_cmd), "%s", val[0] ? val : "external.sh");
        return 0;
    }
    if (!strcasecmp(key, "pbc")) {
        job->pbc_nk = 1;
        for (int i = 0; i < nopt; i++) {
            int nv = 0;
            if (!strncasecmp(opt[i], "nkpoint=", 8) && gjf_int(opt[i] + 8, &nv) && nv > 0)
                job->pbc_nk = nv;
            else
                return gjf_fail(rd, "unsupported PBC option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "opt"))
        return r->opt = 1, opt_opts(rd, job, opt, nopt);
    if (!nopt && !strcasecmp(key, "scan"))
        return r->scan = 1, job->scan_mode = 1, 0;
    if (!strcasecmp(key, "irc")) {
        r->irc = 1;
        for (int i = 0; i < nopt; i++) {
            int val = 0;
            if (!strcasecmp(opt[i], "forward"))
                job->irc_dir = 1;
            else if (!strcasecmp(opt[i], "reverse"))
                job->irc_dir = -1;
            else if (!strcasecmp(opt[i], "both"))
                job->irc_dir = 0;
            else if (!strcasecmp(opt[i], "calcfc")) { /* default */
            } else if (!strncasecmp(opt[i], "maxpoints=", 10) && gjf_int(opt[i] + 10, &val) && val > 0)
                job->irc_maxpoints = val;
            else if (!strncasecmp(opt[i], "maxcycle=", 9) && gjf_int(opt[i] + 9, &val) && val > 0)
                job->irc_maxpoints = val; /* steps, like MaxPoints */
            else if (!strncasecmp(opt[i], "stepsize=", 9) && gjf_int(opt[i] + 9, &val) && val > 0)
                job->irc_stepsize = 0.01 * (double)val;
            else
                return gjf_fail(rd, "unsupported IRC option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "stable")) {
        r->stab = 1;
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "opt"))
                job->stab_opt = 1;
            else
                return gjf_fail(rd, "unsupported Stable option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "freq"))
        return r->freq = 1, freq_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "scrf"))
        return scrf_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "temperature"))
        return positive(rd, tok, val, &job->temp);
    if (!strcasecmp(key, "pressure"))
        return positive(rd, tok, val, &job->press);
    if (!strcasecmp(key, "geom"))
        return geom_opts(rd, job, opt, nopt);
    if (!strcasecmp(key, "pseudo")) {
        if (nopt != 1 || strcasecmp(opt[0], "read"))
            return gjf_fail(rd, "only Pseudo=Read is supported: %s", tok);
        job->pseudo = 1;
        return 0;
    }
    if (!strcasecmp(key, "guess")) {
        if (!nopt)
            return gjf_fail(rd, "Guess needs an option: %s", tok);
        /* the guess only seeds the SCF: recipes that name one are accepted, and only Read/Alter steer it */
        static const char *const GPATH[] = { "harris", "huckel", "core", "indo", "oldhuckel", "am1", "rdscale",
            "nomix", "extra", "noextra", "fock", "nofock", "save", "always", NULL };
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "read") || !strcasecmp(opt[i], "checkpoint"))
                job->guess_read = 1;
            else if (!strcasecmp(opt[i], "mix"))
                job->guess_mix = 1;
            else if (!strcasecmp(opt[i], "alter"))
                job->guess_alter = 1;
            else if (!strncasecmp(opt[i], "densitymix", 10) && (opt[i][10] == '\0' || opt[i][10] == '=')) { /* default mixing, kept */
            } else if (!gjf_listed(opt[i], GPATH))
                return gjf_fail(rd, "unsupported Guess option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "symmetry") || !strcasecmp(key, "symm")) {
        if (nopt != 1 || strcasecmp(opt[0], "none"))
            return gjf_fail(rd, "only Symmetry=None is supported");
        r->nosymm = 1;
        return 0;
    }
    if (!strcasecmp(key, "int") || !strcasecmp(key, "integral")) {
        for (int i = 0; i < nopt; i++) {
            const char *o = opt[i];
            if (!strcasecmp(o, "x2c"))
                job->rel = 1;
            else if (!strcasecmp(o, "dkh2") || !strcasecmp(o, "dkh"))
                job->rel = 2;
            else if (!strcasecmp(o, "fine") || !strcasecmp(o, "grid=fine"))
                job->grid_lvl = 2;
            else if (!strcasecmp(o, "ultrafine") || !strcasecmp(o, "grid=ultrafine"))
                job->grid_lvl = 3;
            else if (!strcasecmp(o, "superfine") || !strcasecmp(o, "grid=superfine"))
                job->grid_lvl = 4;
            else if (!strcasecmp(o, "sg1") || !strcasecmp(o, "grid=sg1") || !strcasecmp(o, "grid=coarse"))
                job->grid_lvl = 1;
            else if (!strncasecmp(o, "grid", 4)) { /* fallback */
            } else
                return gjf_fail(rd, "unsupported Integral option: %s", o);
        }
        return 0;
    }
    /* optional output and resource keywords */
    if (!strcasecmp(key, "nmr")) {
        for (int i = 0; i < nopt; i++)
            if (strcasecmp(opt[i], "giao"))
                return gjf_fail(rd, "unsupported NMR option: %s", opt[i]);
        return job->prop_flags |= 1, 0;
    }
    if (!strcasecmp(key, "epr"))
        return job->prop_flags |= 2, 0;
    if (!strcasecmp(key, "charge")) {
        for (int i = 0; i < nopt; i++)
            if (strcasecmp(opt[i], "check"))
                return gjf_fail(rd, "unsupported Charge option: %s", opt[i]);
        return job->charge_flag = (nopt && !strcasecmp(opt[0], "check")) ? 2 : 1, 0;
    }
    if (!strcasecmp(key, "nbo"))
        return job->prop_flags |= 16, 0;
    if (!strcasecmp(key, "aim"))
        return job->prop_flags |= 512, 0;
    if (!strcasecmp(key, "pop")) {
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "nbo"))
                job->prop_flags |= 16;
            else if (!strcasecmp(opt[i], "chelpg"))
                job->prop_flags |= 32;
            else if (!strcasecmp(opt[i], "mk"))
                job->prop_flags |= 64;
            else if (!strcasecmp(opt[i], "hirshfeld"))
                job->prop_flags |= 128;
            else if (!strcasecmp(opt[i], "cm5"))
                job->prop_flags |= 256;
            else if (!strcasecmp(opt[i], "aim"))
                job->prop_flags |= 512;
            else
                return gjf_fail(rd, "unsupported Pop option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "output")) {
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "wfn"))
                job->out_wfn = 1;
            else if (!strcasecmp(opt[i], "wfx"))
                job->out_wfn = 2;
            else if (!strcasecmp(opt[i], "molden"))
                job->out_wfn = 3;
            else
                return gjf_fail(rd, "unsupported Output option: %s", opt[i]);
        }
        return 0;
    }
    if (!strcasecmp(key, "cube")) {
        job->cube_kind = 1;
        for (int i = 0; i < nopt; i++) {
            if (!strcasecmp(opt[i], "density"))
                job->cube_kind = 1;
            else if (!strcasecmp(opt[i], "orbitals"))
                job->cube_kind = 2;
            else if (!strcasecmp(opt[i], "potential"))
                job->cube_kind = 3;
        }
        return 0;
    }
    if (!strcasecmp(key, "density")) {
        job->cube_kind = 1;
        return 0;
    }
    static const char *const EXTRA[] = { "pop", "maxdisk", "test", "notest", NULL };
    if (gjf_listed(key, EXTRA))
        return 0;
    if (!strcasecmp(key, "empiricaldispersion")) {
        if (nopt != 1)
            return gjf_fail(rd, "EmpiricalDispersion needs one option: %s", tok);
        if (!strcasecmp(opt[0], "gd3"))
            return job->disp = 1, 0;
        if (!strcasecmp(opt[0], "gd3bj"))
            return job->disp = 2, 0;
        return gjf_fail(rd, "unsupported EmpiricalDispersion option: %s", opt[0]);
    }
    if (!strcasecmp(key, "iop")) {
        if (!nopt)
            return gjf_fail(rd, "IOp needs overlay/op=value: %s", tok);
        for (int i = 0; i < nopt; i++) {
            int ov = 0, op = 0;
            char *eq = strchr(opt[i], '=');
            if (!eq || sscanf(opt[i], "%d/%d=", &ov, &op) != 2)
                return gjf_fail(rd, "unsupported IOp: %s", opt[i]);
            char *end = NULL;
            const long v = strtol(eq + 1, &end, 10);
            if (!end || *end || v > 2147483647L)
                return gjf_fail(rd, "unsupported IOp: %s", opt[i]);
            if (ov == 3 && op == 76)
                job->iop376 = (int)v;
            else if (ov == 3 && op == 77)
                job->iop377 = (int)v;
            else if (ov == 3 && op == 78)
                job->iop378 = (int)v;
            else if (ov == 1 && op == 7)
                job->iop17 = (int)v;
            else if (ov == 1 && op == 152)
                job->iop1152 = (int)v;
            else
                return gjf_fail(rd, "unsupported IOp: %d/%d", ov, op);
        }
        return 0;
    }
    if (!strcasecmp(key, "7f") || !strcasecmp(key, "densityfit") || !strcasecmp(key, "denfit")) {
        /* recipes of an already-converged fit; precision and metric switches stay rejected */
        static const char *const DFPATH[] = { "iterative", "noniterative", "coulomb", "jnormalization",
            "aonormalization", NULL };
        for (int i = 0; i < nopt; i++)
            if (!gjf_listed(opt[i], DFPATH))
                return gjf_fail(rd, "unsupported DensityFit option: %s", opt[i]);
        return 0;
    }
    if (!strcasecmp(key, "polar")) {
        /* static polarizabilities; dynamic, Raman and optical-rotation variants need response the engine lacks */
        if (nopt)
            return gjf_fail(rd, "unsupported Polar option: %s", tok);
        r->polar = 1;
        return 0;
    }
    if (nopt)
        return gjf_fail(rd, "unsupported keyword: %s", tok);
    if (!strcasecmp(key, "gfinput"))
        return job->gfinput = 1, 0;
    if (!strcasecmp(key, "gfprint"))
        return job->gfprint = 1, 0;
    if (!strcasecmp(key, "sp"))
        return r->sp = 1, 0;
    if (!strcasecmp(key, "force"))
        return r->force = 1, 0;
    if (!strcasecmp(key, "5d"))
        return r->pure = 1, 0;
    if (!strcasecmp(key, "6d"))
        return r->cart = 1, 0;
    if (!strcasecmp(key, "nosymm") || !strcasecmp(key, "nosymmetry"))
        return r->nosymm = 1, 0;
    if (!strcasecmp(key, "gd3"))
        return job->disp = 1, 0;
    if (!strcasecmp(key, "gd3bj"))
        return job->disp = 2, 0;
    return gjf_fail(rd, "unsupported keyword: %s", tok);
}

int gjf_route(gjf_rd *rd, gjf_job *job) {
    /* drop the "#", "#p", "#n" or "#t" marker and the blanks around "=" and before "(" */
    char in[GJF_TEXT], out[GJF_TEXT];
    snprintf(in, sizeof(in), "%s", job->route + 1);
    char *s = in;
    job->level = GJF_NORMAL;
    if (*s && strchr("pPnNtT", *s) && (!s[1] || isspace((unsigned char)s[1]))) {
        job->level = strchr("pP", *s) ? GJF_VERBOSE : strchr("tT", *s) ? GJF_TERSE
                                                                       : GJF_NORMAL;
        s++;
    }
    size_t len = 0;
    for (; *s; s++) {
        if (isspace((unsigned char)*s)) {
            const char *n = s;
            while (isspace((unsigned char)*n))
                n++;
            if (*n == '=' || *n == '(' || (len && out[len - 1] == '='))
                continue;
        }
        out[len++] = *s;
    }
    out[len] = '\0';

    char tok[MAXTOK][4 * TOK_CAP];
    const int ntok = gjf_split_cap(out, " \t/,", (char *)tok, 4 * TOK_CAP, MAXTOK);
    if (ntok < 0)
        return gjf_fail(rd, "malformed route section");
    route_t r = { .method = -1, .basis = -1 };
    for (int i = 0; i < ntok; i++)
        if (keyword(rd, tok[i], job, &r))
            return -1;

    const int exc = r.td || r.tda || r.cis;
    /* Force and Opt combine with an excited-state method, which then names the state they act on */
    if (r.sp + r.force + r.opt + r.stab + r.irc + r.scan + r.bomd + r.admp + r.polar > 1 || r.td + r.tda + r.cis > 1)
        return gjf_fail(rd, "one job type and one excited-state method per step");
    if (r.freq && r.force)
        return gjf_fail(rd, "Force and Freq cannot be combined");
    if (!r.freq && (job->temp > 0.0 || job->press > 0.0))
        return gjf_fail(rd, "Temperature and Pressure need Freq");
    job->freq = r.freq;
    if (!(job->temp > 0.0))
        job->temp = 298.15;
    if (!(job->press > 0.0))
        job->press = 1.0;
    job->func = r.method >= 0 ? METHODS[r.method].func : GJF_HF;
    if (r.cis) {
        if ((r.method >= 0 && METHODS[r.method].func != GJF_HF) || r.td || r.tda)
            return gjf_fail(rd, "CIS takes no other method or excited-state keyword");
        job->func = GJF_HF;
    }
    /* overlay 3 remixes the DFT exchange and correlation of a BLYP base, as GetDFT scales ScaHFX and ScaDFX */
    if (job->iop376 || job->iop377 || job->iop378) {
        if (job->func != GJF_BLYP)
            return gjf_fail(rd, "IOp(3/76,3/78) needs BLYP");
        if (job->iop377)
            return gjf_fail(rd, "unsupported IOp: 3/77");
        if (job->iop376 < 0)
            return gjf_fail(rd, "unsupported IOp value: 3/76");
        if (job->oniom_layers)
            return gjf_fail(rd, "IOp with ONIOM is not supported");
        job->iop_hfx = (double)(job->iop376 % 100000) / 10000.0;
        /* without 3/76 the DFT exchange keeps its full weight, as IScDFT defaults to IScale */
        job->iop_dfx[0] = job->iop_dfx[1] = job->iop376 ? (double)(job->iop376 / 100000) / 10000.0 : 1.0;
        if (job->iop378) {
            if (job->iop378 < 0)
                return gjf_fail(rd, "unsupported IOp value: 3/78");
            const int ml = job->iop378 % 100000, mn = job->iop378 / 100000;
            if (ml != mn)
                return gjf_fail(rd, "unsupported IOp value: 3/78");
            job->iop_dfx[2] = job->iop_dfx[3] = (double)ml / 10000.0;
        } else
            job->iop_dfx[2] = job->iop_dfx[3] = 1.0;
        job->iop_custom = 1;
    }
    /* overlay 1 op 7 is the GeoCon RMS-force convergence: -1 tightens, 0 is the 3e-4 default */
    if (job->iop17 < -1)
        return gjf_fail(rd, "unsupported IOp value: 1/7");
    job->opt_conv = job->iop17 < 0 ? 1.0 / 600.0 : job->iop17 ? (double)job->iop17 / 1000000.0
                                                              : 0.0;
    job->basis = BASES[r.basis >= 0 ? r.basis : 0].basis;
    job->label = BASES[r.basis >= 0 ? r.basis : 0].label;
    if (!strcmp(job->label, "GenECP"))
        job->pseudo = 1;
    if (job->pseudo && strcmp(job->basis, "gen"))
        return gjf_fail(rd, "Pseudo=Read needs a general basis: use GenECP");
    if (job->opt_restart)
        job->geom = GJF_GEOM_ALL;
    job->exc = (r.tda || r.cis) ? 2 : r.td ? 1
                                           : 0;
    if (r.polar && exc)
        return gjf_fail(rd, "Polar of an excited state is not supported");
    if (r.polar && job->oniom_layers)
        return gjf_fail(rd, "Polar with ONIOM is not supported");
    job->work = r.force ? GJF_FORCE : r.opt ? GJF_OPT
        : r.stab                            ? GJF_STAB
        : r.irc                             ? GJF_IRC
        : r.scan                            ? GJF_SCAN_JOB
        : r.bomd                            ? GJF_BOMD
        : r.admp                            ? GJF_ADMP
        : r.polar                           ? GJF_POLAR
        : job->exc == 2                     ? GJF_TDA
        : job->exc                          ? GJF_TD
                                            : GJF_SP;
    if (job->gic == 2 && job->work == GJF_OPT)
        job->scan_mode = 2;
    job->nstates = r.nstates ? r.nstates : 3;
    job->spin = r.spin;
    job->full = r.full;
    job->root = exc ? (r.root ? r.root : 1) : 0;
    if (job->root > job->nstates * (r.spin == 2 ? 2 : 1))
        return gjf_fail(rd, "Root is above the states asked for");
    if (r.spin == 2 && (r.force || r.opt || r.freq))
        return gjf_fail(rd, "Force, Opt, and Freq of a state need one spin, not 50-50");
    if (job->guess_mix && job->spin_flag < 0)
        return gjf_fail(rd, "Guess=Mix requires an unrestricted wavefunction");
    job->nosymm = job->nosymm || r.nosymm; /* SCF=(NoSymm) sets it directly; bare NoSymm rides r */
    if (r.pure && r.cart)
        return gjf_fail(rd, "5D and 6D exclude each other");
    /* Pople's polarized sets are Cartesian unless the route says otherwise */
    job->cartd = r.cart || (!r.pure && (!strcmp(job->basis, "631gss") || !strcmp(job->basis, "631gs") || !strcmp(job->basis, "631pgs") || !strcmp(job->basis, "631pgss") || !strcmp(job->basis, "631ppgss") || !strcmp(job->basis, "sdd")));
    return 0;
}
