/* Gaussian's population analysis section: orbital symmetries and energies, Mulliken charges, multipole moments. */
#include "g16.h"
#include <math.h>
#include <string.h>

#define DEBYE 2.541746473f
#define BOHR_PER_ANG 1.8897261246f

static void print_irr(FILE *out, const gdft_prop *p, const int *irr, int cnt, const char *label) {
    for (int i = 0; i < cnt; i++) {
        if (i % 10 == 0) fprintf(out, "%s       %-10s", i ? "\n" : "", i ? "" : label);
        const int r = irr[i];
        char name[8];
        snprintf(name, sizeof(name), "(%s)", r >= 0 ? p->irr_name[r] : "?A");
        fprintf(out, "%s%s", i % 10 ? " " : "", name);
    }
    if (cnt) fprintf(out, "\n");
}

static void print_eigs(FILE *out, const gdft_prop *p, int first, int cnt, const char *kind) {
    for (int i = 0; i < cnt; i++) {
        if (i % 5 == 0) fprintf(out, "%s Alpha %5s eigenvalues -- ", i ? "\n" : "", kind);
        fprintf(out, "%10.5f", p->eps[first + i]);
    }
    if (cnt) fprintf(out, "\n");
}

static void print_chg(FILE *out, const gjf_job *in, const gdft_prop *p) {
    float q[GJF_MAXATM], heavy[GJF_MAXATM], total = 0.0f;
    for (int a = 0; a < in->natm; a++) {
        float pop = 0.0f;
        for (int b = 0; b < in->natm; b++) pop += p->cond[a * in->natm + b];
        q[a] = heavy[a] = (float)(in->z[a] - in->ncore[a]) - pop;
        total += q[a];
    }
    fprintf(out, " Mulliken charges:\n%16d\n", 1);
    for (int a = 0; a < in->natm; a++) fprintf(out, "%6d  %-2s%11.6f\n", a + 1, g16_symbol(in->z[a]), q[a]);
    fprintf(out, " Sum of Mulliken charges =%10.5f\n", total);
    /* every hydrogen joins its nearest heavy atom */
    for (int a = 0; a < in->natm; a++) {
        if (in->z[a] != 1) continue;
        int near = -1;
        double best = 0.0;
        for (int b = 0; b < in->natm; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++) r2 += pow(in->xyz[3 * a + k] - in->xyz[3 * b + k], 2);
            if (in->z[b] > 1 && (near < 0 || r2 < best)) near = b, best = r2;
        }
        if (near >= 0) heavy[near] += q[a], heavy[a] = 0.0f;
    }
    fprintf(out, " Mulliken charges with hydrogens summed into heavy atoms:\n%16d\n", 1);
    for (int a = 0; a < in->natm; a++)
        if (in->z[a] > 1) fprintf(out, "%6d  %-2s%11.6f\n", a + 1, g16_symbol(in->z[a]), heavy[a]);
}

/* "XX=      value" entries, per_line to a line */
static void print_terms(FILE *out, const float *vals, const char *const *names, int cnt, int per_line, int width,
                        float unit) {
    for (int k = 0; k < cnt; k++)
        fprintf(out, "%*s=%20.4f%s", width, names[k], vals[k] * unit, (k + 1) % per_line && k + 1 < cnt ? "" : "\n");
}

static void print_moms(FILE *out, const gjf_job *in, const gdft_prop *p) {
    static const char *const LBLS[GDFT_NMOM] = {
        "X",    "Y",    "Z",    "XX",   "YY",   "ZZ",   "XY",   "XZ",   "YZ",   "XXX",  "YYY",  "ZZZ",
        "XYY",  "XXY",  "XXZ",  "XZZ",  "YZZ",  "YYZ",  "XYZ",  "XXXX", "YYYY", "ZZZZ", "XXXY", "XXXZ",
        "YYYX", "YYYZ", "ZZZX", "ZZZY", "XXYY", "XXZZ", "YYZZ", "XXYZ", "YYXZ", "ZZXY",
    };
    const float ang = 1.0f / BOHR_PER_ANG;
    fprintf(out, " Electronic spatial extent (au):  <R**2>=%20.4f\n", p->r2);
    fprintf(out, " Charge=%20.4f electrons\n", (float)in->charge);
    const float *mu = p->mom, tot = sqrtf(mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]);
    fprintf(out, " Dipole moment (field-independent basis, Debye):\n");
    fprintf(out, "    X=%20.4f    Y=%20.4f    Z=%20.4f  Tot=%20.4f\n", mu[0] * DEBYE, mu[1] * DEBYE, mu[2] * DEBYE,
            tot * DEBYE);
    if (in->level == GJF_TERSE) return;
    const float *quad = p->mom + 3, avg = (quad[0] + quad[1] + quad[2]) / 3.0f;
    const float traceless[6] = {quad[0] - avg, quad[1] - avg, quad[2] - avg, quad[3], quad[4], quad[5]};
    fprintf(out, " Quadrupole moment (field-independent basis, Debye-Ang):\n");
    print_terms(out, quad, LBLS + 3, 6, 3, 5, DEBYE * ang);
    fprintf(out, " Traceless Quadrupole moment (field-independent basis, Debye-Ang):\n");
    print_terms(out, traceless, LBLS + 3, 6, 3, 5, DEBYE * ang);
    fprintf(out, " Octapole moment (field-independent basis, Debye-Ang**2):\n");
    print_terms(out, p->mom + 9, LBLS + 9, 10, 4, 5, DEBYE * ang * ang);
    fprintf(out, " Hexadecapole moment (field-independent basis, Debye-Ang**3):\n");
    print_terms(out, p->mom + 19, LBLS + 19, 15, 4, 5, DEBYE * ang * ang * ang);
}

/* Fortran D format with twelve decimals, as in 9.189533762935D+00 */
void g16_print_dexp(FILE *out, const char *label, double val) {
    char buf[40];
    snprintf(buf, sizeof(buf), "%19.12E", val);
    char *e = strchr(buf, 'E');
    if (e) *e = 'D';
    fprintf(out, "%s%s", label, buf);
}

void g16_print_orbsym(FILE *out, const gdft_prop *p) {
    if (!p->nirr) return;
    fprintf(out, " Orbital symmetries:\n");
    g16_print_irreps(out, p, p->irr);
}

void g16_print_irreps(FILE *out, const gdft_prop *p, const int *irr) {
    print_irr(out, p, irr, p->nocc, "Occupied");
    print_irr(out, p, irr + p->nocc, p->nmo - p->nocc, "Virtual");
}

void g16_print_pop(FILE *out, const gjf_job *in, const gdft_prop *p, double nn) {
    static const char *rule = " **********************************************************************";
    const int nocc = p->nocc, nvir = p->nmo - p->nocc;
    fprintf(out, "\n%s\n\n            Population analysis using the SCF Density.\n\n%s\n\n", rule, rule);
    if (p->nirr) {
        g16_print_orbsym(out, p);
        fprintf(out, " The electronic state is 1-%s.\n", p->irr_name[0]);
    }
    print_eigs(out, p, 0, nocc, " occ.");
    print_eigs(out, p, nocc, nvir, "virt.");
    fprintf(out, "          Condensed to atoms (all electrons):\n");
    for (int first = 0; first < in->natm && in->level != GJF_TERSE; first += 6) {
        fprintf(out, "%16d", first + 1);
        for (int b = first + 1; b < first + 6 && b < in->natm; b++) fprintf(out, "%11d", b + 1);
        fprintf(out, "\n");
        for (int a = 0; a < in->natm; a++) {
            fprintf(out, "%6d  %-2s", a + 1, g16_symbol(in->z[a]));
            for (int b = first; b < first + 6 && b < in->natm; b++) fprintf(out, "%11.6f", p->cond[a * in->natm + b]);
            fprintf(out, "\n");
        }
    }
    print_chg(out, in, p);
    print_moms(out, in, p);
    if (in->level == GJF_TERSE) return;
    g16_print_dexp(out, " N-N=", nn);
    g16_print_dexp(out, " E-N=", p->en);
    g16_print_dexp(out, "  KE=", p->ke);
    fprintf(out, "\n");
    for (int r = 0; r < p->nirr; r++) {
        fprintf(out, " Symmetry %-4s", p->irr_name[r]);
        g16_print_dexp(out, " KE=", p->sym_ke[r]);
        fprintf(out, "\n");
    }
}
