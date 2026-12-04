/* Gaussian's population analysis section: orbital symmetries and energies, Mulliken charges, multipole moments. */
#include "g16.h"
#include <math.h>
#include <string.h>

#define DEBYE 2.541746473
#define BOHR_PER_ANG 1.8897261246

static void print_irr(FILE *out, const gdft_prop *p, const int *irr, int cnt, const char *label) {
    for (int i = 0; i < cnt; i++) {
        if (i % 10 == 0)
            fprintf(out, "%s       %-10s", i ? "\n" : "", i ? "" : label);
        const int r = irr[i];
        char name[8];
        snprintf(name, sizeof(name), "(%s)", r >= 0 ? p->irr_name[r] : "?A");
        fprintf(out, "%s%s", i % 10 ? " " : "", name);
    }
    if (cnt)
        fprintf(out, "\n");
}

static void print_eigs(FILE *out, const char *spin, const double *eps, int cnt, const char *kind) {
    for (int i = 0; i < cnt; i++) {
        if (i % 5 == 0)
            fprintf(out, "%s%s %5s eigenvalues -- ", i ? "\n" : "", spin, kind);
        fprintf(out, "%10.5f", eps[i]);
    }
    if (cnt)
        fprintf(out, "\n");
}

/* a (natm, natm) matrix in blocks of six columns */
static void print_atoms(FILE *out, const gjf_job *in, const double *mat) {
    for (int first = 0; first < in->natm; first += 6) {
        fprintf(out, "%16d", first + 1);
        for (int b = first + 1; b < first + 6 && b < in->natm; b++)
            fprintf(out, "%11d", b + 1);
        fprintf(out, "\n");
        for (int a = 0; a < in->natm; a++) {
            fprintf(out, "%6d  %-2s", a + 1, g16_symbol(in->z[a]));
            for (int b = first; b < first + 6 && b < in->natm; b++)
                fprintf(out, "%11.6f", mat[a * in->natm + b]);
            fprintf(out, "\n");
        }
    }
}

/* one atom per line, the charge and for two spins its spin density */
static void print_cols(FILE *out, const gjf_job *in, double (*val)[GJF_MAXATM], int ncol, int heavy) {
    fprintf(out, "%16d", 1);
    if (ncol == 2)
        fprintf(out, "%11d", 2);
    fprintf(out, "\n");
    for (int a = 0; a < in->natm; a++) {
        if (heavy && in->z[a] == 1)
            continue;
        fprintf(out, "%6d  %-2s", a + 1, g16_symbol(in->z[a]));
        for (int k = 0; k < ncol; k++)
            fprintf(out, "%11.6f", val[k][a]);
        fprintf(out, "\n");
    }
}

static void print_chg(FILE *out, const gjf_job *in, const gdft_prop *p) {
    double q[2][GJF_MAXATM], total[2] = { 0.0, 0.0 };
    const int ncol = p->nspin == 2 ? 2 : 1;
    const char *what = ncol == 2 ? "Mulliken charges and spin densities" : "Mulliken charges";
    for (int a = 0; a < in->natm; a++) {
        double pop = 0.0, spin = 0.0;
        for (int b = 0; b < in->natm; b++)
            pop += p->cond[a * in->natm + b];
        for (int b = 0; ncol == 2 && b < in->natm; b++)
            spin += p->spin[a * in->natm + b];
        q[0][a] = (double)(in->z[a] - in->ncore[a]) - pop, q[1][a] = spin;
        total[0] += q[0][a], total[1] += spin;
    }
    fprintf(out, " %s:\n", what);
    print_cols(out, in, q, ncol, 0);
    fprintf(out, " Sum of Mulliken charges =%10.5f", total[0]);
    if (ncol == 2)
        fprintf(out, "%10.5f", total[1]);
    fprintf(out, "\n");
    /* every hydrogen joins its nearest heavy atom */
    for (int a = 0; a < in->natm; a++) {
        if (in->z[a] != 1)
            continue;
        int near = -1;
        double best = 0.0;
        for (int b = 0; b < in->natm; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++)
                r2 += pow(in->xyz[3 * a + k] - in->xyz[3 * b + k], 2);
            if (in->z[b] > 1 && (near < 0 || r2 < best))
                near = b, best = r2;
        }
        for (int k = 0; near >= 0 && k < ncol; k++)
            q[k][near] += q[k][a], q[k][a] = 0.0;
    }
    fprintf(out, " %s with hydrogens summed into heavy atoms:\n", what);
    print_cols(out, in, q, ncol, 1);
}

/* "XX=      value" entries, per_line to a line */
static void print_terms(FILE *out, const double *vals, const char *const *names, int cnt, int per_line, int width,
    double unit) {
    for (int k = 0; k < cnt; k++)
        fprintf(out, "%*s=%20.4f%s", width, names[k], vals[k] * unit, (k + 1) % per_line && k + 1 < cnt ? "" : "\n");
}

static void print_moms(FILE *out, const gjf_job *in, const gdft_prop *p) {
    static const char *const LBLS[GDFT_NMOM] = {
        "X",
        "Y",
        "Z",
        "XX",
        "YY",
        "ZZ",
        "XY",
        "XZ",
        "YZ",
        "XXX",
        "YYY",
        "ZZZ",
        "XYY",
        "XXY",
        "XXZ",
        "XZZ",
        "YZZ",
        "YYZ",
        "XYZ",
        "XXXX",
        "YYYY",
        "ZZZZ",
        "XXXY",
        "XXXZ",
        "YYYX",
        "YYYZ",
        "ZZZX",
        "ZZZY",
        "XXYY",
        "XXZZ",
        "YYZZ",
        "XXYZ",
        "YYXZ",
        "ZZXY",
    };
    const double ang = 1.0 / BOHR_PER_ANG;
    fprintf(out, " Electronic spatial extent (au):  <R**2>=%20.4f\n", p->r2);
    fprintf(out, " Charge=%20.4f electrons\n", (double)in->charge);
    const double *mu = p->mom, tot = sqrt(mu[0] * mu[0] + mu[1] * mu[1] + mu[2] * mu[2]);
    fprintf(out, " Dipole moment (field-independent basis, Debye):\n");
    fprintf(out, "    X=%20.4f    Y=%20.4f    Z=%20.4f  Tot=%20.4f\n", mu[0] * DEBYE, mu[1] * DEBYE, mu[2] * DEBYE,
        tot * DEBYE);
    if (in->level == GJF_TERSE)
        return;
    const double *quad = p->mom + 3, avg = (quad[0] + quad[1] + quad[2]) / 3.0;
    const double traceless[6] = { quad[0] - avg, quad[1] - avg, quad[2] - avg, quad[3], quad[4], quad[5] };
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
    if (e)
        *e = 'D';
    fprintf(out, "%s%s", label, buf);
}

void g16_print_orbsym(FILE *out, const gdft_prop *p) {
    if (!p->nirr)
        return;
    fprintf(out, " Orbital symmetries:\n");
    g16_print_irreps(out, p, p->irr, p->nspin == 2 ? p->irr_b : NULL);
}

static void print_set(FILE *out, const gdft_prop *p, const int *irr, int nocc) {
    print_irr(out, p, irr, nocc, "Occupied");
    print_irr(out, p, irr + nocc, p->nmo - nocc, "Virtual");
}

void g16_print_irreps(FILE *out, const gdft_prop *p, const int *irr, const int *irr_b) {
    if (irr_b)
        fprintf(out, " Alpha Orbitals:\n");
    print_set(out, p, irr, p->nocc);
    if (!irr_b)
        return;
    fprintf(out, " Beta  Orbitals:\n");
    print_set(out, p, irr_b, p->nbeta);
}

int g16_state_irr(const gdft_prop *p, const int *irr, const int *irr_b) {
    /* doubly occupied orbitals are totally symmetric together */
    int state = 0;
    if (!irr_b)
        return state;
    for (int i = 0; i < p->nocc && i < p->nmo; i++) {
        if (irr[i] < 0)
            return -1;
        state = p->prod[state][irr[i]];
    }
    for (int i = 0; i < p->nbeta && i < p->nmo; i++) {
        if (irr_b[i] < 0)
            return -1;
        state = p->prod[state][irr_b[i]];
    }
    return state;
}

void g16_print_pop(FILE *out, const gjf_job *in, const gdft_prop *p, double nn) {
    static const char *rule = " **********************************************************************";
    const int unres = p->nspin == 2;
    fprintf(out, "\n%s\n\n            Population analysis using the SCF Density.\n\n%s\n\n", rule, rule);
    if (p->nirr) {
        g16_print_orbsym(out, p);
        const int state = g16_state_irr(p, p->irr, unres ? p->irr_b : NULL);
        if (state >= 0)
            fprintf(out, " The electronic state is %d-%s.\n", in->mult, p->irr_name[state]);
    }
    print_eigs(out, " Alpha", p->eps, p->nocc, " occ.");
    print_eigs(out, " Alpha", p->eps + p->nocc, p->nmo - p->nocc, "virt.");
    if (unres) {
        print_eigs(out, "  Beta", p->eps_b, p->nbeta, " occ.");
        print_eigs(out, "  Beta", p->eps_b + p->nbeta, p->nmo - p->nbeta, "virt.");
    }
    fprintf(out, "          Condensed to atoms (all electrons):\n");
    if (in->level != GJF_TERSE && in->pop_level != 1)
        print_atoms(out, in, p->cond);
    if (unres && in->level != GJF_TERSE && in->pop_level != 1) {
        fprintf(out, "          Atomic-Atomic Spin Densities.\n");
        print_atoms(out, in, p->spin);
    }
    if (in->pop_mo && p->mopop && p->nmo > 0) {
        const double thr = (double)(in->pop_thresh > 0.0 ? in->pop_thresh : 0.01);
        fprintf(out, " Condensed to atoms (MO Mulliken weights >= %.4g):\n", thr);
        for (int s = 0; s < (unres ? 2 : 1); s++) {
            const double *mw = p->mopop + (size_t)s * (size_t)p->nmo * (size_t)in->natm;
            for (int m = 0; m < p->nmo; m++) {
                fprintf(out, " %s MO %4d:", unres ? (s ? "Beta " : "Alpha") : "     ", m + 1);
                for (int a = 0; a < in->natm; a++) {
                    const double w = mw[(size_t)m * (size_t)in->natm + (size_t)a];
                    if (fabs(w) >= thr)
                        fprintf(out, " %d(%s)=%.4f", a + 1, g16_symbol(in->z[a]), w);
                }
                fprintf(out, "\n");
            }
        }
    }
    print_chg(out, in, p);
    print_moms(out, in, p);
    if (in->level == GJF_TERSE)
        return;
    g16_print_dexp(out, " N-N=", nn);
    g16_print_dexp(out, " E-N=", p->en);
    g16_print_dexp(out, "  KE=", p->ke);
    fprintf(out, "\n");
    for (int r = 0; r < p->nirr; r++) {
        fprintf(out, " Symmetry %-4s", p->irr_name[r]);
        g16_print_dexp(out, " KE=", p->sym_ke[r]);
        fprintf(out, "\n");
    }
    fflush(out);
}
