/* Tier-1 parser fuzz for the g16 front end (seeded, deterministic, no libFuzzer).
 * Oracle: gjf_next returns +1/-1, err[] non-empty on -1; ASan/UBSan must stay silent.
 * Seeds: curated human inputs x cross-products of the parity option universe. */
#include "gjf.h"
#include "pgauss.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
/* reject-seed universe (generated): classify empirically */
#include "reject_seeds.h"
_Static_assert(sizeof(REJECT_SEEDS) > 0, "empty reject universe");

static uint64_t rng_state = 0x243F6A8885A308D3ULL;
static uint64_t rnd(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return rng_state;
}

/* seed axes: link0 lines, route lines, molecule bodies; ROUTE mixes valid new-branch combos (accept) with
 * named-reject options (contract oracle tolerates both), TD/grid axes, and multi-step Link1 jobs are covered
 * deterministically below (EXPECT/MULTI) since the random cross-product composes single route lines only */
static const char *const LINK0[] = { "", "%mem=1GB\n%nprocshared=4\n", "%chk=a.chk\n", "%oldchk=b.chk\n%chk=a.chk\n", "%mem=8XB\n", "%bogus=1\n", "%chk=\n", "%cpu=0-3\n", "%mem=1GB\n%bogus=1\n" };
static const char *const ROUTE[] = { "# HF/STO-3G SP\n", "#p B3LYP/6-31G(d,p) Opt Freq\n", "# MP2/cc-pVDZ SCF=(Tight,MaxCycle=128)\n", "# PBE/STO-3G NoSymm SCF=Tight\n", "# HF/STO-3G Freq=(Numer,NFreq=3)\n", "# B3LYP/STO-3G SCRF=(Solvent=water,NonEq)\n", "# HF/STO-3G Cube=(MO=5)\n", "# HF/STO-3G Density=Transition\n", "# HF/STO-3G MM(CutRad=5.0)\n", "# ONIOM(HF/STO-3G:PM7)=EmbedCharge\n", "# HF/STO-3G ZINDO(Add)\n", "# HF/STO-3G PBC(CellRange=2)\n", "# HF/STO-3G Polar(Step=2)\n", "# HF/STO-3G SCF=(DSymm)\n", "# HF/STO-3G CASSCF(2,2)\n", "# HF/STO-3G TD=(NStates=2,NAC)\n", "# PBE/STO-3G Int=Grid=SG1 SP\n", "# HF/STO-3G Freq=Anharmonic\n", "# HF/STO-3G Freq=(Anharmonic,Cubic)\n",
    "# HF/STO-3G Density\n", "# HF/STO-3G Cube=Orbitals\n", "# HF/STO-3G Population=NBO\n", "# HF/STO-3G SCRF(Solvent=water,Eps=78.3553)\n", "# HF/STO-3G IRCMax(MaxCyc=200)\n", "# HF/STO-3G PBC(NCellK=2)\n", "# CCSD/STO-3G CC(MaxCyc=200)\n", "# CASSCF(2,2)/STO-3G CAS(MaxCyc=50)\n", "# CCSD/STO-3G CC(Convergence=1e-5)\n", "# EOMCCSD/STO-3G EOM(CCConvergence=1e-5)\n",
    "# HF/STO-3G CPHF(MaxCyc=100,Grid=Fine)\n", "# HF/STO-3G DensityFit(Convergence=1e-9)\n", "# HF/STO-3G ADMP(ElectronMass=0.2,MaxPoints=1,StepSize=0.5)\n",
    "# HF/STO-3G SCRF(Radii=Bondi,Alpha=1.2)\n", "# HF/STO-3G SCRF(MaxExtIt=200,QConv=1e-7)\n", "# HF/STO-3G PBC(NCellDFT=3,CellRange=2.5)\n", "# CASSCF(2,2)/STO-3G CAS(Convergence=1e-4)\n", "# EOMCCSD/STO-3G EOM(Convergence=1e-5)\n", "# ONIOM(ScaleCharge=2.0)/STO-3G\n", "# HF/STO-3G CPHF(Convergence=1e-3)\n", "# HF/STO-3G SCRF(A0=0.5)\n", "# HF/STO-3G SCRF(NSph=1)\n", "# HF/STO-3G SCRF(SphereOnH)\n", "# HF/STO-3G PBC(NCellDFT=3)\n", "# HF/STO-3G SCRF(RSolv=0.8)\n", "# HF/STO-3G SCRF(RMin=2.0)\n", "# BLYP/STO-3G TD=(Singlets,NStates=6)\n", "# HF/STO-3G Stable=Opt\n", "# HF/STO-3G Guess=Read\n", "# PBE/STO-3G Int=UltraFine SCF=Tight SP\n", "# B3LYP/STO-3G TD=(Singlets,NStates=3,NonEqSolv) SCRF=(Solvent=Water) SP\n", "# B3LYP/STO-3G Int=SuperFine TD=(Singlets,NStates=3,EqSolv) SCRF=(Solvent=Acetonitrile) SP\n", "# B3LYP/BogusBasis Opt\n",
    "# QCISD/STO-3G QCI(MaxCyc=150)\n", "# CISD/STO-3G CI(MaxCyc=150)\n", "# EOMCCSD/STO-3G EOM(MaxCyc=100)\n",
    "# CASSCF(2,2)/6-31G(d) CAS(MaxCyc=50)\n", "# HF/STO-3G IRC(MaxPoints=5) IRCMax(MaxCyc=10)\n",
    "# B3LYP/STO-3G TD=(Singlets,NStates=4,Root=2)\n", "# HF/STO-3G TD=(Triplets,NStates=2,NonEqSolv) SCRF=(Solvent=water)\n",
    "# PBE/STO-3G TD(Conver=6)\n", "# B3LYP/STO-3G TD=(50-50,NStates=4)\n", "# PBE/STO-3G Int=Grid=Coarse\n",
    "# BLYP/STO-3G Int=(Grid=UltraFine)\n", "# HF/STO-3G Int=X2C\n", "# HF/STO-3G Int=DKH2\n", "# hF/sTo-3G sP\n", "# HF/STO-3G\tSP\n", "# HF B3LYP/STO-3G\n", "# HF/STO-3G SCF=(MaxCycle=50,MaxCycle=100)\n", "# ONIOM(HF/STO-3G:PM7)\n", "# HF/Gen Gen(NZCore=2)\n", "# HF/STO-3G\x01 SP\n", "#\n" };
static const char *const MOL[] = { "t\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "t\n\n0 1\nH\nH 1 0.74\n", "t\n\n0 1\nXx 0 0 0\n", "t\n\n1 2\nH 0 0 0\nH 0 0 5.0\n", "t\n\n0 1\nO\nH 1 0.97\nH 1 0.97 2 104.5\n", "t\n\n0 1\nH 0 0 0\nH-Ghost 0 0 3\n", "t\n\n0 1 0 1\nH(Fragment=1) 0 0 0\nH(Fragment=2) 0 0 0.74\n", "t\n\n0\t1\nH\t0 0 0\nH 0 0 .74\n", "t\n\n0 1\nH 0 0 0\nH-gHoSt 0 0 3\n", "" };

/* deterministic expectations for the new branches: exact rc, and the named err fragment on reject.
 * Accept rows optionally pin the parsed field (NULL skips). Molecule is H2/0-1 throughout. */
static const struct {
    const char *input;
    int rc;
    const char *errsub;
    const char *field;
    double want;
} EXPECT[] = {
    { "# CCSD/STO-3G CC(MaxCyc=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_maxcyc", 200.0 },
    { "# QCISD/STO-3G QCI(MaxCyc=150)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_maxcyc", 150.0 },
    { "# CISD/STO-3G CI(MaxCyc=150)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_maxcyc", 150.0 },
    { "# EOMCCSD/STO-3G EOM(MaxCyc=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "eom_maxcyc", 100.0 },
    { "# CASSCF(2,2)/STO-3G CAS(MaxCyc=50)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cas_maxcyc", 50.0 },
    { "# HF/STO-3G SCRF(Dielectric=36.64)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "eps_ovr", 36.64 },
    { "# HF/STO-3G SCRF(Solvent=acetonitrile,EpsInf=1.776)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "eps_inf_ovr", 1.776 },
    { "# HF/STO-3G TD=(Singlets,NStates=4,Root=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, NULL, 0.0 },
    { "# BLYP/STO-3G Int=(Grid=UltraFine)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, NULL, 0.0 },
    { "# CCSD/STO-3G CC(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CCSD/STO-3G CC(MaxCyc=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CCSD/STO-3G CC(MaxCyc=1000001)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CCSD/STO-3G CC(MaxCyc=x)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# QCISD/STO-3G QCI(MaxCyc=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported QCI option", NULL, 0.0 },
    { "# CISD/STO-3G CI(MaxCyc=1000001)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CI option", NULL, 0.0 },
    { "# EOMCCSD/STO-3G EOM(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported EOM option", NULL, 0.0 },
    { "# CASSCF(2,2)/STO-3G CAS(MaxCyc=-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CAS option", NULL, 0.0 },
    { "# HF/STO-3G EOM(Convergence=7)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "eom_conv", 7.0 },
    { "# HF/STO-3G CC(Convergence=6)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_tol", 6.0 },
    { "# HF/STO-3G SCRF(Eps=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF Eps needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Eps=-2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF Eps needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Eps=abc)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF Eps needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Eps=NaN)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF Eps needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Dielectric=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF Eps needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(EpsInf=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF EpsInf needs", NULL, 0.0 },
    { "# HF/STO-3G PBC(NCellK=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported PBC option", NULL, 0.0 },
    { "# HF/STO-3G IRCMax(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported IRCMax option", NULL, 0.0 },
    { "# HF/STO-3G TD(Conver=9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "Conver needs 1 to 8", NULL, 0.0 },
    { "# HF/STO-3G TD(Root=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "Root must be positive", NULL, 0.0 },
    { "# HF/STO-3G TD(NStates=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "NStates must be positive", NULL, 0.0 },
    { "# CASSCF(2)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "CASSCF needs (nelec, norb)", NULL, 0.0 },
};

/* multi-step Link1 jobs: driven with repeated gjf_next to exhaustion (rc 0 ends); nsteps counts rc 1,
 * fail_at names the 1-based step expected to reject with errsub (0 means every step parses). H2 throughout. */
static const struct {
    const char *input;
    int nsteps;
    int fail_at;
    const char *errsub;
} MULTI[] = {
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G Freq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 2, 0, NULL },
    { "# HF/STO-3G Opt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G Freq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 2, 0, NULL },
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 2, 0, NULL },
    { "# B3LYP/6-31G(d) Opt Freq\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n  --LINK1--  \n# MP2/cc-pVDZ SCF=(Tight,MaxCycle=128)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 2, 0, NULL },
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G NoSuchKw\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, 2, "unsupported keyword" },
    { "# HF/STO-3G bogus=1\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 0, 1, "unsupported keyword" },
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n", 1, 0, NULL },
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n\n\n", 1, 0, NULL },
    { "# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n--Link1--\n# HF/STO-3G SP\n\nt\n\n0 1\nH 0 0 0\nH-Ghost 0 0 3\n", 1, 2, "ghost atoms are not supported" },
};

static const struct {
    const char *input;
    int rc;
    const char *errsub;
    const char *field;
    double want;
} EXPECT2[] = {
    { "# CCSD/STO-3G CC(Convergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_tol", 1e-5 },
    { "# EOMCCSD/STO-3G EOM(CCConvergence=1e-5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "eom_conv", 1e-5 },
    { "# HF/STO-3G CPHF(MaxCyc=100,Grid=Fine)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cphf_maxit", 100.0 },
    { "# HF/STO-3G DensityFit(Convergence=1e-9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "dfit_tol", 1e-9 },
    { "# HF/STO-3G DensityFit(InvToler=1e-10)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "dfit_metric_tol", 1e-10 },
    { "# HF/STO-3G ADMP(ElectronMass=0.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "admp_mass", 0.2 },
    { "# HF/STO-3G SCRF(Radii=Bondi)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_radii_model", 1.0 },
    { "# HF/STO-3G SCRF(Alpha=1.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_radii_scale", 1.2 },
    { "# HF/STO-3G SCRF(MaxExtIt=200)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_maxextit", 200.0 },
    { "# HF/STO-3G PBC(NCellDFT=3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "pbc_ncell_dft", 3.0 },
    { "# CCSD/STO-3G CC(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CCSD/STO-3G CC(Convergence=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CCSD/STO-3G CC(Convergence=x)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# HF/STO-3G CPHF(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CPHF option", NULL, 0.0 },
    { "# HF/STO-3G CPHF(Grid=Bogus)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CPHF option", NULL, 0.0 },
    { "# HF/STO-3G CPHF(Convergence=8)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cphf_conv", 8.0 },
    { "# HF/STO-3G DensityFit(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported DensityFit option", NULL, 0.0 },
    { "# HF/STO-3G DensityFit(InvToler=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported DensityFit option", NULL, 0.0 },
    { "# HF/STO-3G ADMP(ElectronMass=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported ADMP option", NULL, 0.0 },
    { "# HF/STO-3G BOMD(ElectronMass=0.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported BOMD option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Radii=XYZ)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported SCRF option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Alpha=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF cavity scale needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(OFac=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF cavity scale needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(MaxExtIt=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF MaxExtIt needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(QConv=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF threshold needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(PDens=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF threshold needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(RSolv=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_rsolv", 0.5 },
    { "# HF/STO-3G SCRF(RMin=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_rmin", 0.5 },
    { "# HF/STO-3G PBC(NCellMax=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported PBC option", NULL, 0.0 },
    { "# HF/STO-3G PBC(CellRange=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported PBC option", NULL, 0.0 },
    { "# HF/STO-3G PBC(NCellK=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported PBC option", NULL, 0.0 },
    { "# HF/STO-3G CAS(Convergence=6)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cas_conv", 6.0 },
    { "# HF/STO-3G EOM(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported EOM option", NULL, 0.0 },
    { "# HF/STO-3G CPHF(MaxCyc=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cphf_maxit", 100.0 },
    { "# HF/STO-3G ADMP(DKE=0.05)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "md_dke", 0.05 },
    { "# HF/STO-3G BOMD(NTraj=4)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "md_ntraj", 4.0 },
    { "# HF/STO-3G BOMD(RTemp=300.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "md_rtemp", 300.0 },
    { "# HF/STO-3G Freq=(Anharmonic,GVPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "vpt2_k11min", 200.0 },
    { "# HF/STO-3G Int=Acc2E=12\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "int_acc2e", 1e-12 },
    { "# HF/STO-3G Int=ECPAcc=10\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "int_ecpacc", 1e-10 },
    { "# HF/STO-3G Int=BasisTransform=8\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "int_basistransform", 1e-8 },
    { "# HF/STO-3G Freq=(Anharmonic,PT2Model=Bogus)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported Freq option", NULL, 0.0 },
    { "# HF/STO-3G Int=Acc2E=0\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported Integral option", NULL, 0.0 },
    { "# HF/STO-3G BOMD(NTraj=2,ReadVelocity)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "NTraj>1 needs no ReadVelocity", NULL, 0.0 },
    { "# HF/STO-3G Polar(Step=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "polar_step", 0.0002 },
    { "# HF/STO-3G Pop(ThreshOrbitals=5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "pop_mo", 1.0 },
    { "# HF/STO-3G SCRF(Surface=ISWIG)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_surface", 1.0 },
    { "# HF/STO-3G ADMP(NKE=0.03)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "md_dke", 0.03 },
    { "# HF/STO-3G BOMD(NSample=5,Sample=Boltzmann)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "md_ntraj", 5.0 },
    { "# HF/STO-3G Freq=(Anharmonic,HDCPT2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "vpt2_k11min", 200.0 },
    { "# HF/STO-3G Pop(Orbitals)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "pop_mo", 1.0 },
    { "# HF/STO-3G CPHF(Grid=Fine)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "grid_lvl", 2.0 },
    { "# HF/STO-3G CPHF(MaxCyc=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CPHF option", NULL, 0.0 },
    { "# HF/STO-3G CPHF(Grid=Bogus)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CPHF option", NULL, 0.0 },
    { "# HF/STO-3G DensityFit(Convergence=1e-9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "dfit_tol", 1e-9 },
    { "# HF/STO-3G DensityFit(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported DensityFit option", NULL, 0.0 },
    { "# HF/STO-3G ADMP(ElectronMass=0.2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "admp_mass", 0.2 },
    { "# HF/STO-3G ADMP(ElectronMass=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported ADMP option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Radii=Bondi)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_radii_model", 1.0 },
    { "# HF/STO-3G SCRF(Radii=XYZ)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported SCRF option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(Alpha=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF cavity scale needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(MaxExtIt=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF MaxExtIt needs", NULL, 0.0 },
    { "# HF/STO-3G PBC(NCellMax=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported PBC option", NULL, 0.0 },
    { "# HF/STO-3G CC(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CC option", NULL, 0.0 },
    { "# CASSCF(2,2)/STO-3G CAS(Convergence=1e-4)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cas_conv", 1e-4 },
    { "# HF/STO-3G CAS(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CAS option", NULL, 0.0 },
    { "# ONIOM(ScaleCharge=2.0)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "oniom_scale", 2.0 },
    { "# ONIOM(ScaleCharge=0)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "ONIOM ScaleCharge needs", NULL, 0.0 },
    { "# ONIOM(ScaleCharge=x)/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "ONIOM ScaleCharge needs", NULL, 0.0 },
    { "# HF/STO-3G CPHF(Convergence=1e-3)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cphf_conv", 1e-3 },
    { "# HF/STO-3G CPHF(Convergence=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported CPHF option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(A0=0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_a0", 0.5 },
    { "# HF/STO-3G SCRF(A0=x)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF A0 needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(NSph=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_nsph", 2.0 },
    { "# HF/STO-3G SCRF(NSph=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF NSph needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(SphereOnH)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_sphere_on_h", 1.0 },
    { "# HF/STO-3G SCRF(SphereOnH=Maybe)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported SCRF option", NULL, 0.0 },
    { "# HF/STO-3G SCRF(ExtraSph)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n0.0 0.0 2.0 1.5\n", 1, NULL, "solv_nextra", 1.0 },
    { "# HF/STO-3G SCRF(RSolv=0.8)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_rsolv", 0.8 },
    { "# HF/STO-3G SCRF(RSolv=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF RSolv needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(RSolv=-1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF RSolv needs", NULL, 0.0 },
    { "# HF/STO-3G SCRF(RMin=2.0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_rmin", 2.0 },
    { "# HF/STO-3G SCRF(RMin=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "solv_rmin", 0.0 },
    { "# HF/STO-3G SCRF(RMin=-0.5)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCRF RMin needs", NULL, 0.0 },
};

static const struct {
    const char *input;
    int rc;
    const char *errsub;
    const char *field;
    double want;
} EXPECT3[] = {
    { "# hF/sTo-3G sP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, NULL, 0.0 },
    { "# HF/STO-3G\tSP\n\nt\n\n0\t1\nH\t0 0 0\nH 0 0 .74\n", 1, NULL, NULL, 0.0 },
    { "# HF/STO-3G SCF=(MaxCycle=50,MaxCycle=100)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "scf_maxit", 100.0 },
    { "# HF/STO-3G SCF=(MaxCycle=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "scf_maxit", 1.0 },
    { "# HF/STO-3G SCF=(MaxCycle=1000000)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "scf_maxit", 1000000.0 },
    { "# HF/STO-3G SCF=(MaxCycle=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "MaxCycle needs a positive number", NULL, 0.0 },
    { "# HF/STO-3G SCF=(MaxCycle=1000001)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "MaxCycle needs a positive number", NULL, 0.0 },
    { "# HF/STO-3G SCF=(Conver=0)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCF Conver needs 1 to 14", NULL, 0.0 },
    { "# HF/STO-3G SCF=(Conver=15)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "SCF Conver needs 1 to 14", NULL, 0.0 },
    { "# CCSD/STO-3G CC(MaxCyc=1)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "cc_maxcyc", 1.0 },
    { "# HF/STO-3G Opt=(MaxCycle=7,MaxCycle=9)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "opt_maxit", 9.0 },
    { "# HF B3LYP/STO-3G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "more than one method", NULL, 0.0 },
    { "# HF/STO-3G 6-31G\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "more than one basis set", NULL, 0.0 },
    { "# ONIOM\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "ONIOM needs (High:Low)", NULL, 0.0 },
    { "# ONIOM(HF/STO-3G)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "ONIOM requires 2 or 3 layers", NULL, 0.0 },
    { "# ONIOM(HF/STO-3G:PM7)=BadOpt\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported ONIOM option", NULL, 0.0 },
    { "# ONIOM(HF/STO-3G:PM7)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, "oniom_layers", 2.0 },
    { "# HF/Gen Gen(NZCore=2)\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n", 1, NULL, "nzcore", 2.0 },
    { "# HF/Gen\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\n", -1, "Gen needs a basis set section", NULL, 0.0 },
    { "# HF/GenECP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n\nH 0\nSTO-3G\n****\n\n", -1, "GenECP needs the potentials", NULL, 0.0 },
    { "# HF/STO-3G\x01 SP\n\nt\n\n0 1\nH 0 0 0\nH 0 0 .74\n", -1, "unsupported keyword", NULL, 0.0 },
    { "# HF/STO-3G SP\n\nt\x7f\n\n0 1\nH 0 0 0\nH 0 0 .74\n", 1, NULL, NULL, 0.0 },
    { "#\n\nt\n\n0 1\nH 0 0 0\nH-gHoSt 0 0 3\n", -1, "ghost atoms are not supported", NULL, 0.0 },
    { "# HF/STO-3G\n\nt\n\n0 1\n", -1, "missing molecule specification", NULL, 0.0 },
    { "# HF/STO-3G\n\nt\n\n\nH 0 0 0\nH 0 0 .74\n", -1, "expected the charge and multiplicity", NULL, 0.0 },
};

static double expect_field(const gjf_job *job, const char *field) {
    if (!strcmp(field, "cc_maxcyc"))
        return (double)job->cc_maxcyc;
    if (!strcmp(field, "eom_maxcyc"))
        return (double)job->eom_maxcyc;
    if (!strcmp(field, "cas_maxcyc"))
        return (double)job->cas_maxcyc;
    if (!strcmp(field, "eps_ovr"))
        return job->eps_ovr;
    if (!strcmp(field, "eps_inf_ovr"))
        return job->eps_inf_ovr;
    if (!strcmp(field, "irc_maxpoints"))
        return (double)job->irc_maxpoints;
    if (!strcmp(field, "pbc_nk"))
        return (double)job->pbc_nk;
    if (!strcmp(field, "cc_tol"))
        return job->cc_tol;
    if (!strcmp(field, "eom_conv"))
        return job->eom_conv;
    if (!strcmp(field, "cphf_maxit"))
        return (double)job->cphf_maxit;
    if (!strcmp(field, "grid_lvl"))
        return (double)job->grid_lvl;
    if (!strcmp(field, "dfit_tol"))
        return job->dfit_tol;
    if (!strcmp(field, "dfit_metric_tol"))
        return job->dfit_metric_tol;
    if (!strcmp(field, "admp_mass"))
        return job->admp_mass;
    if (!strcmp(field, "solv_radii_model"))
        return (double)job->solv_radii_model;
    if (!strcmp(field, "solv_radii_scale"))
        return job->solv_radii_scale;
    if (!strcmp(field, "solv_maxextit"))
        return (double)job->solv_maxextit;
    if (!strcmp(field, "solv_qconv"))
        return job->solv_qconv;
    if (!strcmp(field, "solv_pdens"))
        return job->solv_pdens;
    if (!strcmp(field, "pbc_ncell_dft"))
        return (double)job->pbc_ncell_dft;
    if (!strcmp(field, "md_dke"))
        return job->md_dke;
    if (!strcmp(field, "md_ntraj"))
        return (double)job->md_ntraj;
    if (!strcmp(field, "md_rtemp"))
        return job->md_rtemp;
    if (!strcmp(field, "vpt2_k11min"))
        return job->vpt2_k11min;
    if (!strcmp(field, "int_acc2e"))
        return job->int_acc2e;
    if (!strcmp(field, "int_ecpacc"))
        return job->int_ecpacc;
    if (!strcmp(field, "int_basistransform"))
        return job->int_basistransform;
    if (!strcmp(field, "polar_step"))
        return job->polar_step;
    if (!strcmp(field, "pop_mo"))
        return (double)job->pop_mo;
    if (!strcmp(field, "solv_surface"))
        return (double)job->solv_surface;
    if (!strcmp(field, "oniom_scale"))
        return job->oniom_scale;
    if (!strcmp(field, "cphf_conv"))
        return job->cphf_conv;
    if (!strcmp(field, "solv_a0"))
        return job->solv_a0;
    if (!strcmp(field, "solv_nsph"))
        return (double)job->solv_nsph;
    if (!strcmp(field, "solv_sphere_on_h"))
        return (double)job->solv_sphere_on_h;
    if (!strcmp(field, "solv_nextra"))
        return (double)job->solv_nextra;
    if (!strcmp(field, "solv_rsolv"))
        return job->solv_rsolv;
    if (!strcmp(field, "solv_rmin"))
        return job->solv_rmin;
    if (!strcmp(field, "cas_conv"))
        return job->cas_conv;
    if (!strcmp(field, "scf_maxit"))
        return (double)job->scf_maxit;
    if (!strcmp(field, "opt_maxit"))
        return (double)job->opt_maxit;
    if (!strcmp(field, "oniom_layers"))
        return (double)job->oniom_layers;
    if (!strcmp(field, "nzcore"))
        return (double)job->nzcore;
    return 0.0;
}

int main(int argc, char **argv) {
    long n = argc > 1 ? atol(argv[1]) : 2000;
    if (argc > 2)
        rng_state = (uint64_t)atol(argv[2]) | 1;
    static gjf_job job;
    static char err[512], buf[8192];
    long naccept = 0, nreject = 0, nempty = 0;
    for (size_t s = 0; s < sizeof(REJECT_SEEDS) / sizeof(*REJECT_SEEDS); s++) {
        const char *cur = REJECT_SEEDS[s];
        err[0] = 0;
        int rc = gjf_next(&cur, &job, err, sizeof(err));
        if (rc != 1 && rc != -1) {
            printf("SEED_BAD_RC %zu\n", s);
            return 2;
        }
        if (rc == -1 && !err[0]) {
            printf("SEED_EMPTY_ERR %zu\n", s);
            return 3;
        }
    }
    printf("reject_seeds: %zu oracle-ok\n", sizeof(REJECT_SEEDS) / sizeof(*REJECT_SEEDS));
    for (size_t s = 0; s < sizeof(EXPECT) / sizeof(*EXPECT); s++) {
        const char *cur = EXPECT[s].input;
        err[0] = 0;
        const int rc = gjf_next(&cur, &job, err, sizeof(err));
        if (rc != EXPECT[s].rc) {
            printf("EXPECT_RC %zu want=%d got=%d input=[%s]\n", s, EXPECT[s].rc, rc, EXPECT[s].input);
            return 4;
        }
        if (rc == 1 && EXPECT[s].field) {
            const double got = expect_field(&job, EXPECT[s].field);
            double want = EXPECT[s].want, diff = got - want;
            if (diff < 0)
                diff = -diff;
            if (diff > 1e-12) {
                printf("EXPECT_FIELD %zu field=%s want=%g got=%g\n", s, EXPECT[s].field, want, got);
                return 4;
            }
        }
        if (rc == -1 && (!err[0] || !strstr(err, EXPECT[s].errsub))) {
            printf("EXPECT_ERR %zu want=[%s] got=[%s]\n", s, EXPECT[s].errsub, err);
            return 4;
        }
    }
    printf("expect: %zu deterministic seeds ok\n", sizeof(EXPECT) / sizeof(*EXPECT));
    for (size_t s = 0; s < sizeof(EXPECT2) / sizeof(*EXPECT2); s++) {
        const char *cur = EXPECT2[s].input;
        err[0] = 0;
        const int rc = gjf_next(&cur, &job, err, sizeof(err));
        if (rc != EXPECT2[s].rc) {
            printf("EXPECT2_RC %zu want=%d got=%d input=[%s]\n", s, EXPECT2[s].rc, rc, EXPECT2[s].input);
            return 6;
        }
        if (rc == 1 && EXPECT2[s].field) {
            const double got = expect_field(&job, EXPECT2[s].field);
            double want = EXPECT2[s].want, diff = got - want;
            if (diff < 0)
                diff = -diff;
            if (diff > 1e-12) {
                printf("EXPECT2_FIELD %zu field=%s want=%g got=%g\n", s, EXPECT2[s].field, want, got);
                return 6;
            }
        }
        if (rc == -1 && (!err[0] || !strstr(err, EXPECT2[s].errsub))) {
            printf("EXPECT2_ERR %zu want=[%s] got=[%s]\n", s, EXPECT2[s].errsub, err);
            return 6;
        }
    }
    printf("expect2: %zu deterministic seeds ok\n", sizeof(EXPECT2) / sizeof(*EXPECT2));
    for (size_t s = 0; s < sizeof(EXPECT3) / sizeof(*EXPECT3); s++) {
        const char *cur = EXPECT3[s].input;
        err[0] = 0;
        const int rc = gjf_next(&cur, &job, err, sizeof(err));
        if (rc != EXPECT3[s].rc) {
            printf("EXPECT3_RC %zu want=%d got=%d input=[%s]\n", s, EXPECT3[s].rc, rc, EXPECT3[s].input);
            return 7;
        }
        if (rc == 1 && EXPECT3[s].field) {
            const double got = expect_field(&job, EXPECT3[s].field);
            double want = EXPECT3[s].want, diff = got - want;
            if (diff < 0)
                diff = -diff;
            if (diff > 1e-12) {
                printf("EXPECT3_FIELD %zu field=%s want=%g got=%g\n", s, EXPECT3[s].field, want, got);
                return 7;
            }
        }
        if (rc == -1 && (!err[0] || !strstr(err, EXPECT3[s].errsub))) {
            printf("EXPECT3_ERR %zu want=[%s] got=[%s]\n", s, EXPECT3[s].errsub, err);
            return 7;
        }
    }
    printf("expect3: %zu deterministic seeds ok\n", sizeof(EXPECT3) / sizeof(*EXPECT3));
    for (size_t s = 0; s < sizeof(MULTI) / sizeof(*MULTI); s++) {
        const char *cur = MULTI[s].input;
        int steps = 0, fail_at = 0;
        char first_err[512] = "";
        for (;;) {
            err[0] = 0;
            const int rc = gjf_next(&cur, &job, err, sizeof(err));
            if (rc == 1) {
                steps++;
                continue;
            }
            if (rc == 0)
                break;
            if (rc != -1) {
                printf("MULTI_RC %zu bad rc=%d\n", s, rc);
                return 5;
            }
            if (!err[0]) {
                printf("MULTI_EMPTY_ERR %zu step=%d\n", s, steps + 1);
                return 5;
            }
            fail_at = steps + 1;
            snprintf(first_err, sizeof(first_err), "%s", err);
            break;
        }
        if (steps != MULTI[s].nsteps || fail_at != MULTI[s].fail_at) {
            printf("MULTI_STEPS %zu want steps=%d fail_at=%d got steps=%d fail_at=%d\n", s, MULTI[s].nsteps,
                MULTI[s].fail_at, steps, fail_at);
            return 5;
        }
        if (fail_at && !strstr(first_err, MULTI[s].errsub)) {
            printf("MULTI_ERR %zu want=[%s] got=[%s]\n", s, MULTI[s].errsub, first_err);
            return 5;
        }
    }
    printf("multi: %zu Link1 jobs ok\n", sizeof(MULTI) / sizeof(*MULTI));
    for (long i = 0; i < n; i++) {
        const char *l = LINK0[rnd() % (sizeof(LINK0) / sizeof(*LINK0))];
        const char *r = ROUTE[rnd() % (sizeof(ROUTE) / sizeof(*ROUTE))];
        const char *m = MOL[rnd() % (sizeof(MOL) / sizeof(*MOL))];
        int p = snprintf(buf, sizeof(buf), "%s%s\n%s", l, r, m);
        if (p < 0 || p >= (int)sizeof(buf))
            continue;
        /* mutations: truncation, byte flip, CRLF */
        switch (rnd() % 5) {
        case 0:
            buf[rnd() % (p > 0 ? p : 1)] = 0;
            break;
        case 1:
            if (p > 2)
                buf[rnd() % p] = (char)('!' + rnd() % 90);
            break;
        case 2:
            for (int k = 0; buf[k]; k++)
                if (buf[k] == '\n' && (rnd() & 1))
                    buf[k] = '\r';
            break;
        default:
            break;
        }
        const char *cur = buf;
        err[0] = 0;
        int rc = gjf_next(&cur, &job, err, sizeof(err));
        if (rc != 1 && rc != -1 && rc != 0) {
            printf("BAD_RC %d seed=%ld input=[%s]\n", rc, i, buf);
            return 2;
        }
        if (rc == 1)
            naccept++;
        else if (rc == 0)
            nempty++;
        else {
            nreject++;
            if (!err[0]) {
                printf("EMPTY_ERR seed=%ld input=[%s]\n", i, buf);
                return 3;
            }
        }
    }
    printf("fuzz_gjf: %ld cases accept=%ld reject=%ld empty=%ld\n", n, naccept, nreject, nempty);

    /* Structured mutation fuzzing: Z-matrices, ModRedundant/GIC, IOp(...), --Link1-- chains */
    static const char *const ZMAT[] = {
        "t\n\n0 1\nH\nH 1 R1\n\nR1=0.74\n",
        "t\n\n0 1\nO\nH 1 rOH\nH 1 rOH 2 aHOH\n\nrOH 0.96\naHOH 104.5\n",
        "t\n\n0 1\nC\nO 1 1.13\nH 1 1.10 2 121.0\nH 1 1.10 2 121.0 3 180.0\n",
        "t\n\n0 1\nX\nH 1 0.5\nH 1 0.5 2 180.0\n",
        "t\n\n0 1\nH\nH 1 R_UNDEF\n",
        "t\n\n0 1\nH\nH 2 0.74\n",
        "t\n\n0 1\nH\nH 1 -0.5\n",
        "t\n\n0 1\nO\nH 1 0.96\nH 1 0.96 2 0.0\n",
    };
    static const char *const MODRED_GIC[] = {
        "",
        "\nB 1 2 F\n",
        "\nB 1 2 S 3 0.1\nA 1 2 3 F\n",
        "\nD 1 2 3 4 F\nX 1 F\n",
        "\nR1=R(1,2) Freeze\nA1=A(1,2,3)\n",
        "\nB 999 1000 F\n",
        "\nR1=R(1,2)+R(2,3) Scan 4 0.05\n",
        "\nGIC_BOGUS(((\n",
    };
    static const char *const IOPS[] = {
        "",
        " IOp(3/76=1000005000)",
        " IOp(5/13=1,6/7=3)",
        " IOp(3/74=-24)",
        " IOp(99/99=-1)",
        " IOp(3/)",
        " IOp(/)",
        " IOp(3/76=99999999999999999999)",
    };
    static const char *const ROUTE_TAIL[] = {
        "#P HF/STO-3G Opt=ModRedundant",
        "#P B3LYP/STO-3G Opt=GIC",
        "#P HF/STO-3G SP",
        "#P MP2/STO-3G Freq",
        "#P HF/STO-3G SCRF=(IEFPCM,Solvent=Water)",
    };

    long nchain = 0, nchain_steps = 0;
    long nstruct = n / 2 > 0 ? n / 2 : 500;
    for (long i = 0; i < nstruct; i++) {
        int steps_in_buf = 1 + (int)(rnd() % 3);
        size_t pos = 0;
        buf[0] = '\0';
        for (int s = 0; s < steps_in_buf; s++) {
            if (s > 0) {
                int w = snprintf(buf + pos, sizeof(buf) - pos, "--Link1--\n");
                if (w < 0 || pos + (size_t)w >= sizeof(buf))
                    break;
                pos += (size_t)w;
            }
            const char *l = LINK0[rnd() % (sizeof(LINK0) / sizeof(*LINK0))];
            const char *r = ROUTE_TAIL[rnd() % (sizeof(ROUTE_TAIL) / sizeof(*ROUTE_TAIL))];
            const char *iop = IOPS[rnd() % (sizeof(IOPS) / sizeof(*IOPS))];
            const char *zm = ZMAT[rnd() % (sizeof(ZMAT) / sizeof(*ZMAT))];
            const char *mr = MODRED_GIC[rnd() % (sizeof(MODRED_GIC) / sizeof(*MODRED_GIC))];
            int w = snprintf(buf + pos, sizeof(buf) - pos, "%s%s%s\n\n%s%s\n", l, r, iop, zm, mr);
            if (w < 0 || pos + (size_t)w >= sizeof(buf))
                break;
            pos += (size_t)w;
        }
        /* Apply random mutations (truncation, byte flip, paren corruption, CRLF) */
        if (pos > 4) {
            switch (rnd() % 6) {
            case 0:
                buf[rnd() % pos] = '\0';
                break;
            case 1:
                buf[rnd() % pos] = (char)('!' + rnd() % 90);
                break;
            case 2:
                buf[rnd() % pos] = '(';
                break;
            case 3:
                buf[rnd() % pos] = ')';
                break;
            case 4:
                for (size_t k = 0; k < pos && buf[k]; k++)
                    if (buf[k] == '\n' && (rnd() & 1))
                        buf[k] = '\r';
                break;
            default:
                break;
            }
        }
        const char *cur = buf;
        for (int guard = 0; guard < 16; guard++) {
            err[0] = 0;
            int rc = gjf_next(&cur, &job, err, sizeof(err));
            if (rc != 1 && rc != -1 && rc != 0) {
                printf("CHAIN_BAD_RC %d seed=%ld\n", rc, i);
                return 8;
            }
            if (rc == 1) {
                nchain_steps++;
                continue;
            }
            if (rc == -1 && !err[0]) {
                printf("CHAIN_EMPTY_ERR seed=%ld\n", i);
                return 8;
            }
            break;
        }
        nchain++;
    }
    printf("fuzz_chain_zmat_modred_iop: %ld jobs steps=%ld\n", nchain, nchain_steps);

    /* pgauss C11 parser fuzzing: pg_parse_gjf, pg_route_*, pg_parse_log, pg_fchk_parse */
    static const char *const LOG_SEEDS[] = {
        " Entering Link 1\n #P HF/STO-3G SP\n SCF Done:  E(RHF) =  -74.963109911     A.U. after    6 cycles\n Normal termination of Gaussian 16\n",
        " #P HF/STO-3G Freq\n Frequencies --   1700.1234   3800.5678   3900.9012\n Error termination via Lnk1e\n",
        " 1\\1\\GINC-NODE\\SP\\RHF\\STO-3G\\H2\\USER\\01-Jan-2026\\0\\\\#P HF/STO-3G\\\\t\\\\0,1\\H,0,0,0\\H,0,0,0.74\\\\HF=-1.1167593\\\\@\n Normal termination\n",
        " Center     Atomic                   Forces (Hartrees/Bohr)\n Number     Number              X              Y              Z\n -------------------------------------------------------------------\n      1        8           0.000000000    0.000000000    0.061451309\n",
    };
    static const char *const FCHK_SEEDS[] = {
        "Water HF/STO-3G\nSP        RHF                                                         STO-3G\nNumber of atoms                            I                3\nCharge                                     I                0\nMultiplicity                               I                1\nTotal Energy                               R    -7.496310991100000E+01\nAtomic numbers                             I   N=           3\n           8           1           1\nCurrent cartesian coordinates              R   N=           9\n  0.0  0.0  0.22  0.0  1.43 -0.88  0.0 -1.43 -0.88\n",
        "Bad FCHK\nSP RHF STO-3G\nAtomic numbers                             I   N=     -5\nTotal Energy                               R    NaN\n",
        "Truncated\nOPT UB3LYP def2-SVP\nCurrent cartesian coordinates              R   N=      999999\n  1.0 2.0\n",
    };
    pg_arena *arena = pg_arena_new();
    if (!arena) {
        printf("PG_ARENA_NEW_FAILED\n");
        return 9;
    }
    long npg = n / 2 > 0 ? n / 2 : 500;
    for (long i = 0; i < npg; i++) {
        pg_arena_reset(arena);
        /* 1. pgauss GJF + route + modredundant + GIC */
        const char *r = ROUTE[rnd() % (sizeof(ROUTE) / sizeof(*ROUTE))];
        const char *m = ZMAT[rnd() % (sizeof(ZMAT) / sizeof(*ZMAT))];
        const char *mr = MODRED_GIC[rnd() % (sizeof(MODRED_GIC) / sizeof(*MODRED_GIC))];
        int p = snprintf(buf, sizeof(buf), "%s\n%s%s\n", r, m, mr);
        if (p > 2 && p < (int)sizeof(buf)) {
            if ((rnd() % 3) == 0)
                buf[rnd() % p] = (char)('!' + rnd() % 90);
            if ((rnd() % 4) == 0)
                buf[rnd() % p] = '\0';
            size_t blen = strlen(buf);
            (void)pg_parse_gjf(arena, buf, blen);
            (void)pg_input_routes(arena, buf);
            (void)pg_route_keywords(arena, buf);
            (void)pg_request(arena, buf);
            (void)pg_route_sections(arena, buf);
            (void)pg_modredundant_line(arena, mr, strlen(mr), 1);
            (void)pg_gic_line(arena, mr, strlen(mr), 1);
        }
        /* 2. pgauss log parser */
        const char *lg = LOG_SEEDS[rnd() % (sizeof(LOG_SEEDS) / sizeof(*LOG_SEEDS))];
        p = snprintf(buf, sizeof(buf), "%s", lg);
        if (p > 2 && p < (int)sizeof(buf)) {
            if ((rnd() % 2) == 0)
                buf[rnd() % p] = (char)(' ' + rnd() % 94);
            if ((rnd() % 3) == 0)
                buf[rnd() % p] = '\0';
            (void)pg_parse_log(arena, buf, strlen(buf), NULL, NULL);
        }
        /* 3. pgauss fchk parser */
        const char *fc = FCHK_SEEDS[rnd() % (sizeof(FCHK_SEEDS) / sizeof(*FCHK_SEEDS))];
        p = snprintf(buf, sizeof(buf), "%s", fc);
        if (p > 2 && p < (int)sizeof(buf)) {
            if ((rnd() % 2) == 0)
                buf[rnd() % p] = (char)(' ' + rnd() % 94);
            if ((rnd() % 3) == 0)
                buf[rnd() % p] = '\0';
            pg_fchk *f = pg_fchk_parse(arena, buf, strlen(buf));
            if (f) {
                (void)pg_fchk_value(arena, f);
                pg_geom geom;
                (void)pg_fchk_geometry(f, &geom);
                pg_vib vib;
                (void)pg_fchk_vibrations(f, &vib);
            }
        }
    }
    pg_arena_free(arena);
    printf("fuzz_pgauss: %ld iterations ok\n", npg);
    return 0;
}
