/* Tier-1 parser fuzz for the g16 front end (seeded, deterministic, no libFuzzer).
 * Oracle: gjf_next returns +1/-1, err[] non-empty on -1; ASan/UBSan must stay silent.
 * Seeds: curated human inputs x cross-products of the parity option universe. */
#include "gjf.h"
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

/* seed axes: link0 lines, route lines, molecule bodies */
static const char *const LINK0[] = { "", "%mem=1GB\n%nprocshared=4\n", "%chk=a.chk\n", "%oldchk=b.chk\n%chk=a.chk\n", "%mem=8XB\n", "%bogus=1\n" };
static const char *const ROUTE[] = { "# HF/STO-3G SP\n", "#p B3LYP/6-31G(d,p) Opt Freq\n", "# MP2/cc-pVDZ SCF=(Tight,MaxCycle=128)\n", "# PBE/STO-3G NoSymm SCF=Tight\n", "# HF/STO-3G Freq=(Anharmonic,Cubic)\n", "# BLYP/STO-3G TD=(Singlets,NStates=6)\n", "# HF/STO-3G Stable=Opt\n", "# HF/STO-3G Guess=Read\n", "# PBE/STO-3G Int=UltraFine SCF=Tight SP\n", "# B3LYP/STO-3G TD=(Singlets,NStates=3,NonEqSolv) SCRF=(Solvent=Water) SP\n", "# B3LYP/STO-3G Int=SuperFine TD=(Singlets,NStates=3,EqSolv) SCRF=(Solvent=Acetonitrile) SP\n", "#\n", "# B3LYP/BogusBasis Opt\n" };
static const char *const MOL[] = { "t\n\n0 1\nH 0 0 0\nH 0 0 .74\n", "t\n\n0 1\nH\nH 1 0.74\n", "t\n\n0 1\nXx 0 0 0\n", "t\n\n1 2\nH 0 0 0\nH 0 0 5.0\n", "" };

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
    return 0;
}
