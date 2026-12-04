/* Harmonic frequencies, normal modes, thermochemistry and force constants of a finished second derivative run, in
 * Gaussian's layout. */
#include "g16.h"
#include "gdft/gdft_analysis.h"
#include "gdft/gdft_common.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* CODATA values in SI units, sourced from gdft_common.h */
static const double PLANCK = GDFT_PLANCK_JS, BOLTZMANN = GDFT_BOLTZMANN_JK, LIGHT = GDFT_LIGHT_CMS;
static const double HARTREE = GDFT_HARTREE_J, BOHR = GDFT_BOHR_M, DALTON = GDFT_DALTON_KG;
static const double AVOGADRO = GDFT_AVOGADRO, ATM_PA = GDFT_ATM_PA, CALORIE = GDFT_CALORIE_J;
/* km/mol of a squared dipole derivative per dalton, in atomic units */
static const double IR_FAC = 974.88011;
/* a rigid motion below this share of the largest one vanishes, as the rotation about the axis of a linear molecule */
static const double RIGID_TOL = 1e-3;
/* moment of inertia, dalton bohr^2, of the axis of a linear molecule */
static const double LINEAR_TOL = 1e-3;
/* vibrational temperature, kelvin, below which a mode is listed on its own */
static const double LOW_MODE = 893.0;

typedef struct {
    int natm, nx, nmode, rank;
    double *mass, *xyz, *hess, *dipd, *rigid, *wnum, *low, *modes, *ir, *raman, *depol_p, *depol_u;
    int has_raman;
} vib_t;

static void vib_free(vib_t *v) {
    free(v->mass), free(v->xyz), free(v->hess), free(v->dipd), free(v->rigid), free(v->wnum), free(v->low);
    free(v->modes), free(v->ir), free(v->raman), free(v->depol_p), free(v->depol_u);
}

static double wnum_factor(void) { return sqrt(HARTREE / (DALTON * BOHR * BOHR)) / (2.0 * M_PI * LIGHT); }

static int analyse(vib_t *v, const g16_trace *t, const gdft_res *res, const double *xyz) {
    const gjf_job *in = t->in;
    const int natm = in->natm, nx = 3 * natm;
    v->natm = natm, v->nx = nx;
    v->mass = malloc((size_t)natm * sizeof(double));
    v->xyz = malloc((size_t)nx * sizeof(double));
    v->hess = malloc((size_t)(nx * nx) * sizeof(double));
    v->dipd = malloc((size_t)(3 * nx) * sizeof(double));
    v->rigid = calloc((size_t)(6 * nx), sizeof(double));
    v->wnum = calloc((size_t)nx, sizeof(double));
    v->low = calloc((size_t)nx, sizeof(double));
    v->modes = calloc((size_t)(nx * nx), sizeof(double));
    v->ir = calloc((size_t)nx, sizeof(double));
    if (!v->mass || !v->xyz || !v->hess || !v->dipd || !v->rigid || !v->wnum || !v->low || !v->modes || !v->ir)
        return -1;
    for (int a = 0; a < natm; a++)
        v->mass[a] = in->iso_mass[a] > 0.0 ? (double)in->iso_mass[a] : gdft_pg_mass(in->z[a]);
    for (int i = 0; i < nx; i++)
        v->xyz[i] = (double)xyz[i];
    for (int i = 0; i < nx * nx; i++)
        v->hess[i] = (double)res->freq->hess[i];
    for (int i = 0; i < 3 * nx; i++)
        v->dipd[i] = (double)res->freq->dipd[i];
    int64_t rank = 0;
    if (gdft_rigid_modes(t->bl, natm, v->mass, v->xyz, RIGID_TOL, v->rigid, &rank))
        return -1;
    v->rank = (int)rank, v->nmode = nx - (int)rank;
    const double fac = (double)wnum_factor(), energy = (double)(PLANCK * LIGHT / HARTREE);
    double zpe = 0.0;
    /* every motion for the list of low frequencies, then the vibrations alone */
    if (gdft_harm(t->bl, natm, v->mass, v->hess, v->rigid, 0, NULL, fac, energy, IR_FAC, v->low, NULL, &zpe, NULL))
        return -1;
    if (gdft_harm(t->bl, natm, v->mass, v->hess, v->rigid, rank, v->dipd, fac, energy, IR_FAC, v->wnum, v->modes,
            &zpe, v->ir))
        return -1;
    if (res->freq->polard && v->nmode > 0) {
        v->has_raman = 1;
        v->raman = calloc((size_t)v->nmode, sizeof(double));
        v->depol_p = calloc((size_t)v->nmode, sizeof(double));
        v->depol_u = calloc((size_t)v->nmode, sizeof(double));
        if (!v->raman || !v->depol_p || !v->depol_u)
            return -1;
        const double a0 = BOHR * 1e10, a04 = a0 * a0 * a0 * a0;
        for (int k = 0; k < v->nmode; k++) {
            double p[9] = { 0.0 };
            for (int i = 0; i < nx; i++) {
                const double w = (double)v->modes[k * nx + i];
                for (int e = 0; e < 9; e++)
                    p[e] += res->freq->polard[i * 9 + e] * w;
            }
            const double alpha = (p[0] + p[4] + p[8]) / 3.0;
            const double dxx = p[0] - p[4], dyy = p[4] - p[8], dzz = p[8] - p[0];
            const double dxy = 0.5 * (p[1] + p[3]), dxz = 0.5 * (p[2] + p[6]), dyz = 0.5 * (p[5] + p[7]);
            const double g2 = 0.5 * (dxx * dxx + dyy * dyy + dzz * dzz + 6.0 * (dxy * dxy + dxz * dxz + dyz * dyz));
            const double a2 = 45.0 * alpha * alpha;
            v->raman[k] = (double)((a2 + 7.0 * g2) * a04);
            v->depol_p[k] = (double)(a2 + 4.0 * g2 > 0.0 ? 3.0 * g2 / (a2 + 4.0 * g2) : 0.0);
            v->depol_u[k] = (double)(a2 + 7.0 * g2 > 0.0 ? 6.0 * g2 / (a2 + 7.0 * g2) : 0.0);
        }
    }
    return 0;
}

/* irrep of one normal mode under the abelian group of the molecule, "?A" when it has none */
static void mode_label(const g16_trace *t, const vib_t *v, const double *mode, char *out, size_t cap) {
    const gjf_job *in = t->in;
    snprintf(out, cap, "A");
    if (in->nosymm)
        return;
    gdft_pg pg;
    snprintf(out, cap, "?A");
    if (gdft_pg_find(v->natm, in->z, v->xyz, t->bl, GDFT_PG_TOL, &pg) || pg.nop != pg.nabel)
        return;
    char names[GDFT_PG_ABEL][4];
    int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], got[GDFT_PG_ABEL] = { 1 };
    const int nirr = gdft_pg_irreps(&pg, names, chi);
    for (int op = 1; op < nirr; op++) {
        /* the operation in the frame of the coordinates: rot^T diag(signs) rot */
        double mat[3][3] = { { 0.0 } };
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++)
                for (int k = 0; k < 3; k++)
                    mat[i][j] += pg.aop[op][k] * (double)pg.rot[3 * k + i] * pg.rot[3 * k + j];
        double dot = 0.0, norm = 0.0;
        for (int a = 0; a < v->natm; a++) {
            double image[3] = { 0.0 }, moved[3] = { 0.0 };
            for (int i = 0; i < 3; i++) {
                image[i] = pg.ctr[i];
                for (int j = 0; j < 3; j++) {
                    image[i] += mat[i][j] * (v->xyz[3 * a + j] - pg.ctr[j]);
                    moved[i] += mat[i][j] * mode[3 * a + j];
                }
            }
            int best = 0;
            double nearest = INFINITY;
            for (int b = 0; b < v->natm; b++) {
                double r2 = 0.0;
                for (int i = 0; i < 3; i++)
                    r2 += pow(image[i] - v->xyz[3 * b + i], 2);
                if (in->z[b] == in->z[a] && r2 < nearest)
                    nearest = r2, best = b;
            }
            for (int i = 0; i < 3; i++)
                dot += moved[i] * mode[3 * best + i], norm += pow(mode[3 * a + i], 2);
        }
        if (!(norm > 0.0) || fabs(dot / norm) < 0.9)
            return;
        got[op] = dot > 0.0 ? 1 : -1;
    }
    for (int r = 0; r < nirr; r++)
        if (!memcmp(got, chi[r], (size_t)nirr * sizeof(int)))
            snprintf(out, cap, "%.3s", names[r]);
}

static void print_modes(const g16_trace *t, const vib_t *v) {
    FILE *out = t->out;
    const double unit = 2.0 * M_PI * LIGHT;
    fprintf(out, " Harmonic frequencies (cm**-1), IR intensities (KM/Mole), Raman scattering\n"
                 " activities (A**4/AMU), depolarization ratios for plane and unpolarized\n"
                 " incident light, reduced masses (AMU), force constants (mDyne/A),\n"
                 " and normal coordinates:\n");
    for (int first = 0; first < v->nmode; first += 3) {
        const int n = v->nmode - first < 3 ? v->nmode - first : 3;
        double mass[3] = { 0.0 };
        for (int k = 0; k < n; k++)
            for (int i = 0; i < v->nx; i++)
                mass[k] += v->mass[i / 3] * pow(v->modes[(first + k) * v->nx + i], 2);
        for (int k = 0; k < n; k++)
            fprintf(out, "%23d", first + k + 1);
        fprintf(out, "\n");
        for (int k = 0, end = 0; k < n; k++) {
            char label[8];
            mode_label(t, v, v->modes + (first + k) * v->nx, label, sizeof(label));
            const int len = (int)strlen(label), start = 23 * k + 22 - len / 2;
            fprintf(out, "%*s%s", start - end, "", label);
            end = start + len;
        }
        fprintf(out, "\n Frequencies --");
        for (int k = 0; k < n; k++)
            fprintf(out, "%*.4f", k ? 23 : 12, v->wnum[first + k]);
        fprintf(out, "\n Red. masses --");
        for (int k = 0; k < n; k++)
            fprintf(out, "%*.4f", k ? 23 : 12, mass[k]);
        fprintf(out, "\n Frc consts  --");
        for (int k = 0; k < n; k++) {
            /* N/m over 100 is mDyne/A */
            const double omega = unit * v->wnum[first + k];
            fprintf(out, "%*.4f", k ? 23 : 12, mass[k] * DALTON * omega * omega / 100.0);
        }
        fprintf(out, "\n IR Inten    --");
        for (int k = 0; k < n; k++)
            fprintf(out, "%*.4f", k ? 23 : 12, v->ir[first + k]);
        if (v->has_raman) {
            fprintf(out, "\n Raman Activ --");
            for (int k = 0; k < n; k++)
                fprintf(out, "%*.4f", k ? 23 : 12, v->raman[first + k]);
            fprintf(out, "\n Depolar (P) --");
            for (int k = 0; k < n; k++)
                fprintf(out, "%*.4f", k ? 23 : 12, v->depol_p[first + k]);
            fprintf(out, "\n Depolar (U) --");
            for (int k = 0; k < n; k++)
                fprintf(out, "%*.4f", k ? 23 : 12, v->depol_u[first + k]);
        }
        fprintf(out, "\n  Atom  AN");
        for (int k = 0; k < n; k++)
            fprintf(out, "%s      X      Y      Z", k ? "  " : "");
        fprintf(out, "\n");
        for (int a = 0; a < v->natm; a++) {
            fprintf(out, "%6d%4d", a + 1, t->in->z[a]);
            for (int k = 0; k < n; k++) {
                const double *d = v->modes + (first + k) * v->nx + 3 * a;
                if (t->in->freq_hpmodes)
                    fprintf(out, "  %9.5f%9.5f%9.5f", d[0], d[1], d[2]);
                else
                    fprintf(out, "  %7.2f%7.2f%7.2f", d[0], d[1], d[2]);
            }
            fprintf(out, "\n");
        }
    }
}

/* rotational symmetry number of a point group name such as C02V, D3H or TD */
static int symmetry_number(const char *name) {
    if (strchr(name, '*'))
        return name[0] == 'D' ? 2 : 1;
    if (name[0] == 'T')
        return 12;
    if (name[0] == 'O')
        return 24;
    if (name[0] == 'I')
        return 60;
    const int order = atoi(name + 1);
    if (name[0] == 'D')
        return order ? 2 * order : 1;
    if (name[0] == 'S')
        return order > 1 ? order / 2 : 1;
    return name[0] == 'C' && order ? order : 1;
}

/* one contribution to the partition function and to the thermal properties, per molecule in units of k */
typedef struct {
    double energy, heat, entropy, ln_q; /* energy in kelvin */
} term_t;

/* Q, log10 Q and ln Q of a partition function given by its logarithm, closing a line whose label is written */
static void print_q(FILE *out, int width, double ln_q) {
    char buf[32];
    fprintf(out, "%*s%18.6f%18.6f\n", width, g16_frac(exp(ln_q), 6, buf, sizeof(buf)), ln_q / log(10.0), ln_q);
}

static void print_part(FILE *out, const char *label, double ln_q) {
    fprintf(out, " %-13s", label);
    print_q(out, 15, ln_q);
}

static void print_row(FILE *out, const char *label, const term_t *x) {
    /* kcal/mol and cal/(mol K) */
    const double gas = BOLTZMANN * AVOGADRO / CALORIE;
    /* a label past its field takes the room from the first column */
    const int len = (int)strlen(label), width = 30 - (len > 13 ? len : 13);
    fprintf(out, " %-13s%*.3f%19.3f%19.3f\n", label, width, x->energy * gas / 1000.0, x->heat * gas, x->entropy * gas);
}

static int print_thermo(g16_trace *t, const vib_t *v, double energy) {
    FILE *out = t->out;
    const gjf_job *in = t->in;
    const int natm = v->natm;
    const double temp = in->temp;
    fprintf(out, "\n -------------------\n - Thermochemistry -\n -------------------\n");
    fprintf(out, " Temperature %9.3f Kelvin.  Pressure %9.5f Atm.\n", temp, in->press);
    double total = 0.0;
    for (int a = 0; a < natm; a++) {
        fprintf(out, " Atom %5d has atomic number %2d and mass %9.5f\n", a + 1, in->z[a], v->mass[a]);
        total += v->mass[a];
    }
    fprintf(out, " Molecular mass: %11.5f amu.\n", total);
    double moments[3] = { 0.0 }, axes[9] = { 0.0 };
    if (natm > 1) {
        if (gdft_inertia(t->bl, natm, v->mass, v->xyz, moments, axes))
            return -1;
        fprintf(out, " Principal axes and moments of inertia in atomic units:\n"
                     "                           1         2         3\n");
        fprintf(out, "     Eigenvalues --  ");
        for (int k = 0; k < 3; k++) {
            /* a value too wide for its field prints as asterisks */
            char buf[32];
            if (snprintf(buf, sizeof(buf), "%10.5f", moments[k]) > 10)
                snprintf(buf, sizeof(buf), "**********");
            fputs(buf, out);
        }
        fputc('\n', out);
        for (int k = 0; k < 3; k++)
            fprintf(out, "           %c%19.5f%10.5f%10.5f\n", "XYZ"[k], axes[k], axes[3 + k], axes[6 + k]);
    }
    gdft_pg pg;
    if (gdft_pg_find(natm, in->z, v->xyz, t->bl, GDFT_PG_THERMO_TOL, &pg))
        return -1;
    const int linear = natm > 1 && moments[0] < LINEAR_TOL;
    const int sigma = in->nosymm ? 1 : symmetry_number(pg.name);
    double theta[3] = { 0.0 }, ghz[3] = { 0.0 };
    for (int k = 0; k < 3; k++) {
        const double inertia = moments[k] * DALTON * BOHR * BOHR;
        if (moments[k] < LINEAR_TOL)
            continue;
        theta[k] = PLANCK * PLANCK / (8.0 * M_PI * M_PI * inertia * BOLTZMANN);
        ghz[k] = PLANCK / (8.0 * M_PI * M_PI * inertia) / 1e9;
    }
    if (natm > 1) {
        const int low = moments[1] - moments[0] < 1e-3 * moments[1], high = moments[2] - moments[1] < 1e-3 * moments[2];
        fprintf(out, " This molecule is %s.\n",
            low && high ? "a spherical top"
                : low   ? "an oblate symmetric top"
                : high  ? "a prolate symmetric top"
                        : "an asymmetric top");
        fprintf(out, " Rotational symmetry number %2d.\n", sigma);
        if (linear) {
            fprintf(out, " Rotational temperature (Kelvin) %12.5f\n", theta[2]);
            fprintf(out, " Rotational constant (GHZ): %17.6f\n", ghz[2]);
        } else {
            fprintf(out, " Rotational temperatures (Kelvin)%13.5f%12.5f%12.5f\n", theta[0], theta[1], theta[2]);
            fprintf(out, " Rotational constants (GHZ):%18.5f%12.5f%12.5f\n", ghz[0], ghz[1], ghz[2]);
        }
    }

    /* translation of an ideal gas, electronic degeneracy and the rigid rotor */
    const double mass = total * DALTON, kt = BOLTZMANN * temp;
    const double volume = kt / (in->press * ATM_PA);
    term_t trans = { 1.5 * temp, 1.5, 0.0, 1.5 * log(2.0 * M_PI * mass * kt / (PLANCK * PLANCK)) + log(volume) };
    trans.entropy = trans.ln_q + 2.5;
    term_t elec = { 0.0, 0.0, log((double)in->mult), log((double)in->mult) };
    term_t rot = { 0.0, 0.0, 0.0, 0.0 };
    if (natm > 1) {
        double e = 0.0, s = 0.0;
        if (gdft_rot_terms(t->bl, natm, v->mass, v->xyz, temp, sigma, LINEAR_TOL, &e, &s))
            return -1;
        rot.heat = linear ? 1.0 : 1.5;
        rot.energy = rot.heat * temp;
        rot.entropy = s * HARTREE / BOLTZMANN;
        rot.ln_q = rot.entropy - rot.heat;
    }

    const int nmode = v->nmode;
    double *temps = malloc((size_t)(nmode + 1) * sizeof(double));
    term_t *mode = malloc((size_t)(nmode + 1) * sizeof(term_t));
    double *bottom = malloc((size_t)(nmode + 1) * sizeof(double));
    if (!temps || !mode || !bottom) {
        free(temps), free(mode), free(bottom);
        return -1;
    }
    term_t vib = { 0.0, 0.0, 0.0, 0.0 };
    double vib_bot = 0.0, zpe = 0.0; /* zpe in kelvin */
    int count = 0, nimag = 0, nlow = 0;
    const double per_wnum = PLANCK * LIGHT / BOLTZMANN;
    const double fscale = in->freq_scale > 0.0 ? in->freq_scale : 1.0;
    for (int k = 0; k < nmode; k++) {
        if (v->wnum[k] < 0.0) {
            nimag++;
            continue;
        }
        const double w_sc = (double)((double)v->wnum[k] * fscale);
        const double th = per_wnum * (double)w_sc, x = th / temp, decay = -expm1(-x);
        double e = 0.0, s = 0.0;
        gdft_vib_terms(1, &w_sc, temp, 0.0, PLANCK * LIGHT / HARTREE, HARTREE / PLANCK, &e, &s);
        term_t *m = &mode[count];
        m->energy = e * HARTREE / BOLTZMANN, m->entropy = s * HARTREE / BOLTZMANN;
        m->heat = x * x * exp(-x) / (decay * decay);
        m->ln_q = -log(decay);
        bottom[count] = m->ln_q - 0.5 * x;
        temps[count] = th;
        zpe += 0.5 * th;
        vib.energy += m->energy, vib.heat += m->heat, vib.entropy += m->entropy, vib.ln_q += m->ln_q;
        vib_bot += bottom[count];
        nlow += th < LOW_MODE;
        count++;
    }
    t->nimag = nimag;
    if (nimag)
        fprintf(out, "%5d imaginary frequencies ignored.\n", nimag);
    const double joule = BOLTZMANN * AVOGADRO * zpe;
    fprintf(out, " Zero-point vibrational energy%13.1f (Joules/Mol)\n%43.5f (Kcal/Mol)\n", joule,
        joule / (CALORIE * 1000.0));
    if (nlow)
        fprintf(out, " Warning -- explicit consideration of %3d degrees of freedom as\n"
                     "           vibrations may cause significant error\n",
            nlow);
    fprintf(out, " Vibrational temperatures: ");
    for (int k = 0; k < count; k++) {
        if (k == 5)
            fprintf(out, "\n %-26s", "         (Kelvin)");
        else if (k && !(k % 5))
            fprintf(out, "\n %26s", "");
        fprintf(out, "%9.2f", temps[k]);
    }
    if (count <= 5)
        fprintf(out, "\n          (Kelvin)");
    fprintf(out, "\n \n");

    const double eh = BOLTZMANN / HARTREE; /* hartree per kelvin */
    const double thermal = eh * (trans.energy + rot.energy + vib.energy);
    const double enthalpy = thermal + eh * temp;
    const double entropy = eh * (trans.entropy + elec.entropy + rot.entropy + vib.entropy);
    const double gibbs = enthalpy - temp * entropy;
    t->zpe = eh * zpe, t->thermal = thermal;
    fprintf(out, " Zero-point correction=%35.6f (Hartree/Particle)\n", t->zpe);
    fprintf(out, " Thermal correction to Energy=%28.6f\n", thermal);
    fprintf(out, " Thermal correction to Enthalpy=%26.6f\n", enthalpy);
    fprintf(out, " Thermal correction to Gibbs Free Energy=%17.6f\n", gibbs);
    fprintf(out, " Sum of electronic and zero-point Energies=%22.6f\n", energy + t->zpe);
    fprintf(out, " Sum of electronic and thermal Energies=%25.6f\n", energy + thermal);
    fprintf(out, " Sum of electronic and thermal Enthalpies=%23.6f\n", energy + enthalpy);
    fprintf(out, " Sum of electronic and thermal Free Energies=%20.6f\n", energy + gibbs);

    const term_t sum = { trans.energy + rot.energy + vib.energy, trans.heat + rot.heat + vib.heat,
        trans.entropy + elec.entropy + rot.entropy + vib.entropy, 0.0 };
    fprintf(out, " \n                     E (Thermal)             CV                S\n"
                 "                      KCal/Mol        Cal/Mol-Kelvin    Cal/Mol-Kelvin\n");
    print_row(out, "Total", &sum);
    print_row(out, "Electronic", &elec);
    print_row(out, "Translational", &trans);
    print_row(out, "Rotational", &rot);
    print_row(out, "Vibrational", &vib);
    char label[32];
    for (int k = 0, n = 1; k < count; k++)
        if (temps[k] < LOW_MODE) {
            snprintf(label, sizeof(label), "Vibration %5d", n++);
            print_row(out, label, &mode[k]);
        }
    const double rest = trans.ln_q + elec.ln_q + rot.ln_q;
    fprintf(out, "                       Q            Log10(Q)             Ln(Q)\n");
    print_part(out, "Total Bot", rest + vib_bot);
    print_part(out, "Total V=0", rest + vib.ln_q);
    print_part(out, "Vib (Bot)", vib_bot);
    for (int k = 0, n = 1; k < count; k++)
        if (temps[k] < LOW_MODE) {
            snprintf(label, sizeof(label), "Vib (Bot) %4d", n++);
            fprintf(out, " %s", label);
            print_q(out, 14, bottom[k]);
        }
    print_part(out, "Vib (V=0)", vib.ln_q);
    for (int k = 0, n = 1; k < count; k++)
        if (temps[k] < LOW_MODE) {
            snprintf(label, sizeof(label), "Vib (V=0) %4d", n++);
            fprintf(out, " %s", label);
            print_q(out, 14, mode[k].ln_q);
        }
    print_part(out, "Electronic", elec.ln_q);
    print_part(out, "Translational", trans.ln_q);
    print_part(out, "Rotational", rot.ln_q);
    fprintf(out, " \n");
    free(temps), free(mode), free(bottom);
    fflush(out);
    return 0;
}

/* lower triangle of the force constants in the input orientation, in blocks of five columns */
static void print_constants(const g16_trace *t, const gdft_res *res, int nx) {
    FILE *out = t->out;
    double *turned = malloc((size_t)(nx * nx) * sizeof(double));
    if (!turned)
        return;
    for (int i = 0; i < nx; i += 3)
        for (int j = 0; j < nx; j += 3) {
            double block[9], back[9];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    block[3 * a + b] = res->freq->hess[(i + a) * nx + j + b];
            g16_block_back(t->frame, block, back);
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    turned[(i + a) * nx + j + b] = back[3 * a + b];
        }
    fprintf(out, " Force constants in Cartesian coordinates: \n");
    for (int first = 0; first < nx; first += 5) {
        fprintf(out, "   ");
        for (int j = first; j < nx && j < first + 5; j++)
            fprintf(out, "%14d", j + 1);
        fprintf(out, " \n");
        for (int i = first; i < nx; i++) {
            fprintf(out, "%7d", i + 1);
            for (int j = first; j <= i && j < first + 5; j++) {
                char buf[32];
                const double x = turned[i * nx + j];
                fprintf(out, "%14s", g16_frac(x, 6, buf, sizeof(buf)));
            }
            fprintf(out, "\n");
        }
    }
    free(turned);
}

int g16_print_freq(g16_trace *t, const gdft_res *res, const double *xyz) {
    FILE *out = t->out;
    const gjf_job *in = t->in;
    vib_t v = { 0 };
    if (analyse(&v, t, res, xyz)) {
        vib_free(&v);
        return -1;
    }
    /* xx, yx, yy, zx, zy, zz */
    const double *p = res->freq->polar;
    fprintf(out, "  Exact polarizability:%8.3f%8.3f%8.3f%8.3f%8.3f%8.3f\n", p[0], p[3], p[4], p[6], p[7], p[8]);
    fprintf(out, " Full mass-weighted force constant matrix:\n Low frequencies ---");
    const int shown = v.nx < 9 ? v.nx : 9;
    for (int k = 0; k < shown; k++)
        fprintf(out, "%s%10.4f", k == 6 ? "\n Low frequencies ---" : "", v.low[k]);
    fprintf(out, "\n");
    int nimag = 0;
    for (int k = 0; k < v.nmode; k++)
        nimag += v.wnum[k] < 0.0;
    if (nimag)
        fprintf(out, " ******%5d imaginary frequencies (negative Signs) ****** \n", nimag);
    if (v.nmode)
        print_modes(t, &v);
    int status = print_thermo(t, &v, res->energy);
    if (!status) {
        g16_print_forces(out, in, t->frame, res->grad);
        if (!in->freq_noprint_fc)
            print_constants(t, res, v.nx);
    }
    vib_free(&v);
    return status;
}

int g16_print_vib_ext(g16_trace *t, const gdft_job *job, const gdft_res *res, const double *xyz) {
    const gjf_job *in = t->in;
    if (!in->freq_anharm && !in->freq_fc)
        return 0;
    vib_t v = { 0 };
    if (analyse(&v, t, res, xyz))
        return vib_free(&v), -1;
    FILE *out = t->out;
    if (in->freq_anharm && v.nmode > 0) {
        double *aw = calloc((size_t)v.nmode, sizeof(double)), azpe = 0.0;
        if (!aw)
            return vib_free(&v), -1;
        if (gdft_vpt2_run(job, res->freq->hess, v.modes, v.wnum, v.nmode, v.mass, aw, &azpe) == 0) {
            fprintf(out, "\n Anharmonic Frequencies (cm**-1):\n");
            for (int k = 0; k < v.nmode; k++)
                fprintf(out, "   Mode %4d:   Harm = %10.4f   Anharm = %10.4f\n", k + 1, v.wnum[k], aw[k]);
            fprintf(out, " Anharmonic Zero-Point Energy = %12.4f cm**-1\n", azpe);
        }
        free(aw);
    }
    if (in->freq_fc && v.nmode > 0) {
        double *hr = calloc((size_t)v.nmode, sizeof(double)), *bw = calloc((size_t)v.nmode, sizeof(double)),
               *bi = calloc((size_t)v.nmode, sizeof(double));
        if (!hr || !bw || !bi) {
            free(hr), free(bw), free(bi);
            return vib_free(&v), -1;
        }
        if (gdft_fcht_run(t->bl, v.natm, v.nmode, v.mass, v.xyz, v.xyz, v.modes, v.modes, v.wnum, 0.1, in->freq_fc, hr, bw, bi) == 0) {
            fprintf(out, "\n Franck-Condon / Herzberg-Teller Vibronic Spectrum:\n");
            for (int k = 0; k < v.nmode; k++)
                fprintf(out, "   Mode %4d:   Wnum = %10.2f   HR = %8.4f   Int = %10.4f\n",
                    k + 1, bw[k], hr[k], bi[k]);
        }
        free(hr);
        free(bw);
        free(bi);
    }
    vib_free(&v);
    fflush(out);
    return 0;
}
