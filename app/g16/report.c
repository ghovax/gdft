#ifdef __EMSCRIPTEN__
#include <emscripten.h>
EM_JS(void, rw_on_scf_js, (int step, int cycle, double energy, double err), {
    if (Module.onProgress)
        Module.onProgress({ stage : "scf", step, cycle, energy, err });
});
EM_JS(void, rw_on_td_js, (int step, int iter, int nroot, double e1_ev, double err), {
    if (Module.onProgress)
        Module.onProgress({ stage : "td", step, iter, nroot, e1_ev, err });
});
EM_JS(void, rw_on_freq_js, (int step, int done, int total), {
    if (Module.onProgress)
        Module.onProgress({ stage : "freq", step, done, total });
});
EM_JS(void, rw_on_cphf_js, (int phase, int iter, double err, double tol, int conv, int total), {
    if (Module.onProgress)
        Module.onProgress({ stage : phase < 4 ? "hess" : "cphf", phase, iter, err, tol, conv, total });
});
EM_JS(void, rw_on_opt_js, (int step, int maxstep, double energy, double fmax, double frms, int converged), {
    if (Module.onProgress)
        Module.onProgress({ stage : "opt", step, maxstep, energy, fmax, frms, converged : !!converged });
});
#endif
/* Gaussian 16 layout of the log sections; only computed quantities are printed. */
#include "build_id.h"
#include "g16.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define BOHR_ANG 1.8897261246257702
#define HARTREE_EV 27.211386245988
#define EV_NM 1239.841984

/* text between two rules of dashes as wide as it, wrapped at 70 columns */
static void print_boxed(FILE *out, const char *text) {
    static const char *dashes = "----------------------------------------------------------------------";
    const int len = (int)strlen(text), width = len < 70 ? len : 70;
    fprintf(out, " %.*s\n", width, dashes);
    for (int i = 0; i < len; i += 70)
        fprintf(out, " %.70s\n", text + i);
    fprintf(out, " %.*s\n", width, dashes);
}

double g16_nn_energy(const gjf_job *in, const double *xyz) {
    double e = 0.0;
    for (int a = 0; a < in->natm; a++)
        for (int b = 0; b < a; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++)
                r2 += pow(xyz[3 * a + k] - xyz[3 * b + k], 2);
            e += (in->z[a] - in->ncore[a]) * (in->z[b] - in->ncore[b]) / sqrt(r2);
        }
    return e;
}

void g16_print_banner(FILE *out, const char *exe, const char *ipath, const char *opath, const char *scratch) {
    char in[PATH_MAX] = "-", dir[PATH_MAX] = ".", full[PATH_MAX], date[32] = "";
    if (ipath && !realpath(ipath, in))
        snprintf(in, sizeof(in), "%s", ipath);
    const char *slash = strrchr(scratch, '/');
    if (slash)
        snprintf(dir, sizeof(dir), "%.*s", (int)(slash - scratch), scratch);
    if (!realpath(dir, full))
        snprintf(full, sizeof(full), "%s", dir);
    const time_t now = time(NULL);
    struct tm tm;
    if (localtime_r(&now, &tm))
        strftime(date, sizeof(date), "%e-%b-%Y", &tm);
    fprintf(out, " Entering Gaussian System, Link 0=%s\n", exe);
    if (ipath)
        fprintf(out, " Input=%s\n Output=%s\n", ipath, opath);
    fprintf(out, " Initial command:\n %s \"%s\" -scrdir=\"%s/\"\n", exe, in, full);
    fprintf(out, " Entering Link 1 = %s PID=%10ld.\n  \n", exe, (long)getpid());
    static const char *rule = " ******************************************";
    fprintf(out, "%s\n Gaussian 16:  %s %s\n                %s \n%s\n", rule, G16_BUILD, G16_BUILD_DATE, date, rule);
}

/* a coordinate as Gaussian echoes it: four decimals with the trailing zeros blanked */
static void print_echo(FILE *out, double x) {
    char buf[32];
    snprintf(buf, sizeof(buf), "%10.4f", fabs(x) < 5e-5 ? 0.0 : x);
    for (size_t k = strlen(buf); k > 1 && buf[k - 1] == '0'; k--)
        buf[k - 1] = ' ';
    fprintf(out, "%s", buf);
}

/* the molecule specification: Z-matrices as written, Cartesians in angstrom */
static void print_spec(FILE *out, const gjf_job *in) {
    if (!in->zmatrix) {
        for (int a = 0; a < in->natm; a++) {
            fprintf(out, " %-2s%16s", g16_symbol(in->z[a]), "");
            for (int k = 0; k < 3; k++)
                print_echo(out, in->xyz[3 * a + k] / BOHR_ANG);
            fprintf(out, "\n");
        }
    } else {
        size_t len = in->mol_len;
        while (len && strchr(" \t\r\n", in->mol[len - 1]))
            len--;
        for (const char *s = in->mol; s < in->mol + len; s += strcspn(s, "\n") + 1) {
            size_t width = strcspn(s, "\r\n");
            if (s + width > in->mol + len)
                width = (size_t)(in->mol + len - s);
            fprintf(out, " %.*s\n", (int)width, s);
        }
    }
    fprintf(out, " \n");
}

void g16_link(g16_trace *t, int next) {
    if (t->in->level != GJF_VERBOSE)
        return;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const double wall = (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec, cpu = (double)clock() / CLOCKS_PER_SEC;
    if (t->link) {
        char date[64] = "";
        const time_t now = time(NULL);
        struct tm tm;
        if (localtime_r(&now, &tm))
            strftime(date, sizeof(date), "%a %b %e %H:%M:%S %Y", &tm);
        fprintf(t->out, " Leave Link %4d at %s, cpu:%18.1f elap:%18.1f\n", t->link, date, cpu - t->cpu, wall - t->wall);
    }
    const int first = !t->link;
    t->link = next, t->wall = wall, t->cpu = cpu;
    /* link 1 is the one the banner announced */
    if (first || !next)
        return;
    const char *slash = strrchr(t->exe, '/');
    const int dir = slash ? (int)(slash - t->exe + 1) : 0;
    fprintf(t->out, " (Enter %.*sl%d.exe)\n", dir, t->exe, next);
}

/* the most abundant isotope of the elements Gaussian logs on this machine describe: mass number, mass, twice the
 * nuclear spin, quadrupole moment in fm^2 and magnetic moment in nuclear magnetons */
typedef struct {
    int z, a;
    double mass;
    int spin;
    double quad, mag;
} isotope;

static const isotope ISOTOPES[] = {
    { 1, 1, 1.0078250, 1, 0.0, 2.792846 },
    { 2, 4, 4.0026032, 0, 0.0, 0.0 },
    { 6, 12, 12.0, 0, 0.0, 0.0 },
    { 7, 14, 14.0030740, 2, 2.044, 0.403761 },
    { 8, 16, 15.9949146, 0, 0.0, 0.0 },
    { 35, 79, 78.9183361, 3, 31.3, 2.106399 },
};

static const isotope *find_isotope(int z) {
    for (size_t i = 0; i < sizeof(ISOTOPES) / sizeof(ISOTOPES[0]); i++)
        if (ISOTOPES[i].z == z)
            return &ISOTOPES[i];
    return NULL;
}

/* the atom counts and the nuclear table of #p, omitted for elements without data */
static void print_nuclei(FILE *out, const gjf_job *in) {
    static const char *const NAME[] = { "IAtWgt=", "AtmWgt=", "NucSpn=", "AtZEff=", "NQMom=", "NMagM=", "AtZNuc=" };
    fprintf(out, " NAtoms=%7d NQM=%9d NQMF=%8d NMMI=%7d NMMIF=%7d\n", in->natm, in->natm, 0, 0, 0);
    fprintf(out, "                NMic=       0 NMicF=      0.\n");
    for (int a = 0; a < in->natm; a++)
        if (!find_isotope(in->z[a]))
            return;
    fprintf(out, "                    Isotopes and Nuclear Properties:\n");
    fprintf(out, " (Nuclear quadrupole moments (NQMom) in fm**2, nuclear magnetic moments (NMagM)\n");
    fprintf(out, "  in nuclear magnetons)\n\n");
    for (int at = 0; at < in->natm; at += 10) {
        const int end = in->natm < at + 10 ? in->natm : at + 10;
        fprintf(out, "  Atom");
        for (int a = at; a < end; a++)
            fprintf(out, a == at ? "%10d" : "%12d", a + 1);
        fprintf(out, "\n");
        for (int row = 0; row < 7; row++) {
            fprintf(out, " %-7s", NAME[row]);
            for (int a = at; a < end; a++) {
                const isotope *s = find_isotope(in->z[a]);
                if (row == 0 || row == 2)
                    fprintf(out, "%12d", row ? s->spin : s->a);
                else
                    fprintf(out, "%12.7f", row == 1 ? s->mass : row == 3 ? -0.0
                            : row == 4                                   ? s->quad
                            : row == 5                                   ? s->mag
                                                                         : (double)in->z[a]);
            }
            fprintf(out, "\n");
        }
    }
}

/* the functional codes and scalings Gaussian prints for the supported methods */
static void print_functional_id(FILE *out, int func) {
    static const struct {
        int code;
        const char *dft, *name;
        double hfx, dfx[4];
    } FUNC[GJF_FUNC_COUNT] = {
        [GJF_HF] = { 0, "F", "Ex=HF Corr=None", 1.0, { 1.0, 1.0, 1.0, 1.0 } },
        [GJF_SVWN5] = { 201, "T", "Ex=S Corr=VWN5", 0.0, { 1.0, 1.0, 1.0, 1.0 } },
        [GJF_PBE] = { 1009, "T", "Ex=PBE Corr=PBE", 0.0, { 1.0, 1.0, 1.0, 1.0 } },
        [GJF_BLYP] = { 402, "T", "Ex=B Corr=LYP", 0.0, { 1.0, 1.0, 1.0, 1.0 } },
        [GJF_B3LYP] = { 402, "T", "Ex+Corr=B3LYP", 0.2, { 0.8, 0.72, 1.0, 0.81 } },
        [GJF_PBE0] = { 1009, "T", "Ex+Corr=PBE1PBE", 0.25, { 0.75, 0.75, 1.0, 1.0 } }
    };
    if (func < 0 || func >= GJF_FUNC_COUNT || !FUNC[func].dft)
        func = GJF_HF;
    fprintf(out, " IExCor=%5d DFT=%s %s ExCW=0 ScaHFX=%10.6f\n", FUNC[func].code, FUNC[func].dft, FUNC[func].name,
        FUNC[func].hfx);
    fprintf(out, " ScaDFX=");
    for (int i = 0; i < 4; i++)
        fprintf(out, "%10.6f", FUNC[func].dfx[i]);
    fprintf(out, " ScalE2=  1.000000  1.000000\n");
}

static void print_functional(FILE *out, const gjf_job *in) {
    if (in->iop_custom) {
        fprintf(out, " IExCor=  402 DFT=T Ex=B%s Corr=LYP ExCW=0 ScaHFX=%10.6f\n", in->iop_hfx > 0.0 ? "+HF" : "",
            in->iop_hfx);
        fprintf(out, " ScaDFX=%10.6f%10.6f%10.6f%10.6f ScalE2=  1.000000  1.000000\n", in->iop_dfx[0],
            in->iop_dfx[1], in->iop_dfx[2], in->iop_dfx[3]);
        return;
    }
    print_functional_id(out, in->func);
}

void g16_print_header(g16_trace *t) {
    FILE *out = t->out;
    const gjf_job *in = t->in;
    for (const char *s = in->link0; *s; s += strcspn(s, "\n") + 1)
        fprintf(out, " %.*s\n", (int)strcspn(s, "\n"), s);
    if (in->nproc)
        fprintf(out, " Will use up to %4d processors via shared memory.\n", in->nproc);
    print_boxed(out, in->route);
    g16_link(t, 101);
    if (in->geom != GJF_GEOM_ALL)
        print_boxed(out, in->title);
    const int echo = in->geom == GJF_GEOM_INPUT && in->mol;
    if (echo)
        fprintf(out, " Symbolic Z-matrix:\n");
    fprintf(out, " Charge =%3d Multiplicity =%2d\n", in->charge, in->mult);
    if (echo)
        print_spec(out, in);
    if (in->level == GJF_VERBOSE && in->natm > 0 && in->geom == GJF_GEOM_INPUT)
        print_nuclei(out, in);
}

static void print_table(FILE *out, const gjf_job *in, const char *title, const double *xyz) {
    static const char *rule = " ---------------------------------------------------------------------";
    fprintf(out, "                         %s orientation:                          \n%s\n", title, rule);
    fprintf(out, " Center     Atomic      Atomic             Coordinates (Angstroms)\n");
    fprintf(out, " Number     Number       Type             X           Y           Z\n%s\n", rule);
    for (int a = 0; a < in->natm; a++)
        fprintf(out, "%7d%11d%12d    %12.6f%12.6f%12.6f\n", a + 1, in->z[a], 0, xyz[3 * a] / BOHR_ANG,
            xyz[3 * a + 1] / BOHR_ANG, xyz[3 * a + 2] / BOHR_ANG);
    fprintf(out, "%s\n", rule);
}

/* lower triangle in blocks of five columns */
static void print_dists(FILE *out, const gjf_job *in, const double *xyz) {
    fprintf(out, "                    Distance matrix (angstroms):\n");
    for (int first = 0; first < in->natm; first += 5) {
        fprintf(out, "%21d", first + 1);
        for (int b = first + 1; b < first + 5 && b < in->natm; b++)
            fprintf(out, "%11d", b + 1);
        fprintf(out, "\n");
        for (int a = first; a < in->natm; a++) {
            fprintf(out, "%6d  %-2s", a + 1, g16_symbol(in->z[a]));
            for (int b = first; b < first + 5 && b <= a; b++) {
                double r2 = 0.0;
                for (int k = 0; k < 3; k++)
                    r2 += pow(xyz[3 * a + k] - xyz[3 * b + k], 2);
                fprintf(out, "%11.6f", sqrt(r2) / BOHR_ANG);
            }
            fprintf(out, "\n");
        }
    }
}

void g16_formula(const gjf_job *in, int ones, char *buf, size_t cap) {
    int cnt[128] = { 0 }, carbon = 0;
    for (int i = 0; i < in->natm; i++)
        cnt[in->z[i]]++, carbon |= in->z[i] == 6;
    size_t at = 0;
    buf[0] = '\0';
    for (int lead = carbon ? 0 : 2; at < cap;) {
        int best = lead == 0 ? 6 : lead == 1 ? 1
                                             : 0;
        for (int z = 1; z < 128 && lead >= 2; z++)
            if (cnt[z] && (!best || strcmp(g16_symbol(z), g16_symbol(best)) < 0))
                best = z;
        if (lead >= 2 && !best)
            break;
        lead += lead < 2;
        if (!cnt[best])
            continue;
        at += (size_t)snprintf(buf + at, cap - at, "%s", g16_symbol(best));
        if ((cnt[best] > 1 || ones) && at < cap)
            at += (size_t)snprintf(buf + at, cap - at, "%d", cnt[best]);
        cnt[best] = 0;
    }
    if (in->charge && at < cap)
        at += (size_t)snprintf(buf + at, cap - at, "(%d%c)", abs(in->charge), in->charge > 0 ? '+' : '-');
    if (in->mult > 1 && at < cap)
        snprintf(buf + at, cap - at, "(%d)", in->mult);
}

static void print_stoich(FILE *out, const gjf_job *in) {
    char formula[256];
    g16_formula(in, 0, formula, sizeof(formula));
    fprintf(out, " Stoichiometry    %s\n", formula);
}

void g16_print_geom(FILE *out, const gjf_job *in, const g16_frame *f, const gdft_blas *bl, const double *xyz) {
    const int full = in->level != GJF_TERSE;
    double given[3 * GJF_MAXATM];
    g16_frame_back(f, in->natm, xyz, 1, given);
    double now[3 * GJF_MAXATM], ghz[3] = { 0.0, 0.0, 0.0 };
    for (int i = 0; i < 3 * in->natm; i++)
        now[i] = (double)xyz[i];
    gdft_pg pg;
    if (gdft_pg_find(in->natm, in->z, now, bl, GDFT_PG_TOL, &pg))
        pg = f->pg;
    if (full)
        print_table(out, in, "Input", given);
    print_dists(out, in, given);
    if (in->nosymm) {
        fprintf(out, " Symmetry turned off by external request.\n");
        if (full)
            print_stoich(out, in);
        fprintf(out, " Framework group  C1[X]\n Deg. of freedom%6d\n", in->natm > 2 ? 3 * in->natm - 6 : 1);
        if (full)
            fprintf(out, "%-34s%-8sNOp%4d\n", " Full point group", "C1", 1);
    } else {
        if (full)
            print_stoich(out, in);
        fprintf(out, " Framework group  %s\n Deg. of freedom%6d\n", pg.frame, pg.dof);
        if (full) {
            fprintf(out, "%-34s%-8sNOp%4d\n", " Full point group", pg.name, pg.nop);
            fprintf(out, "%-34s%-8sNOp%4d\n", " Largest Abelian subgroup", pg.abel, pg.nabel);
            fprintf(out, "%-34s%-8sNOp%4d\n", " Largest concise Abelian subgroup", pg.conc, pg.nconc);
        }
        print_table(out, in, "Standard", xyz);
    }
    if (!gdft_pg_rotc(in->natm, in->z, now, bl, ghz))
        fprintf(out, " Rotational constants (GHZ):%20.7f%20.7f%20.7f\n", ghz[0], ghz[1], ghz[2]);
}

int g16_nbas(const gjf_job *in, const gdft_job *job) {
    int nbas = 0;
    for (int a = 0; a < in->natm; a++)
        for (int e = 0; e < job->nelem; e++) {
            const gdft_elem *el = &job->elems[e];
            if (el->z != in->z[a] || strcmp(el->basis, job->basis))
                continue;
            for (int s = 0; s < el->nshell; s++)
                nbas += gdft_nfn(el->shs[s].l, el->shs[s].l == 2 && in->cartd) * el->shs[s].nctr;
        }
    return nbas;
}

/* basis function counts, with the symmetry adapted ones of every irrep */
static void print_basis(g16_trace *t, const gdft_job *job) {
    FILE *out = t->out;
    const gjf_job *in = t->in;
    const g16_frame *f = t->frame;
    t->nadapt = 0;
    enum { SHS = 64 * GJF_MAXATM };
    int *at = malloc(3 * SHS * sizeof(int));
    double std[3 * GJF_MAXATM];
    if (!at)
        return;
    int *l = at + SHS, *nctr = l + SHS, nsh = 0, nbas = 0, nprim = 0, ncart = 0;
    for (int a = 0; a < in->natm; a++) {
        const gdft_elem *el = g16_elem(job, in->z[a]);
        for (int s = 0; el && s < el->nshell && nsh < SHS; s++, nsh++) {
            const gdft_sh *sh = &el->shs[s];
            const int cart = (sh->l + 1) * (sh->l + 2) / 2;
            at[nsh] = a, l[nsh] = sh->l, nctr[nsh] = sh->nctr;
            nbas += sh->nctr * gdft_nfn(sh->l, sh->l == 2 && in->cartd), ncart += sh->nctr * cart, nprim += sh->nprim * cart;
        }
        /* the standard frame of the group found for this geometry */
        for (int i = 0; i < 3; i++) {
            double val = 0.0;
            for (int k = 0; k < 3; k++)
                val += f->pg.rot[3 * i + k] * ((double)in->xyz[3 * a + k] - f->pg.ctr[k]);
            std[3 * a + i] = val;
        }
    }
    /* the group of oriented coordinates may sit at another origin than the input one */
    gdft_pg pg;
    double now[3 * GJF_MAXATM];
    for (int i = 0; i < 3 * in->natm; i++)
        now[i] = (double)in->xyz[i];
    const int shown = in->level != GJF_TERSE;
    if (shown) {
        if (!strcmp(in->basis, "gen"))
            fprintf(out, " General basis read from cards:  (%s, 7F)\n", in->cartd ? "6D" : "5D");
        else
            fprintf(out, " Standard basis: %s (%s, 7F)\n", in->label, in->cartd ? "6D" : "5D");
        g16_print_basis(out, in, job);
    }
    /* the counts also serve the symmetry block of the initial guess, which #T prints too */
    if (!in->nosymm && !gdft_pg_find(in->natm, in->z, now, job->bl, GDFT_PG_TOL, &pg)) {
        for (int a = 0; a < in->natm; a++)
            for (int i = 0; i < 3; i++) {
                double val = 0.0;
                for (int k = 0; k < 3; k++)
                    val += pg.rot[3 * i + k] * (now[3 * a + k] - pg.ctr[k]);
                std[3 * a + i] = val;
            }
        char name[GDFT_PG_ABEL][4];
        int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], cnt[GDFT_PG_ABEL];
        const int nirr = gdft_pg_irreps(&pg, name, chi);
        for (int cart = 1; cart >= 0; cart--) {
            /* with Cartesian d shells, none above d, both counts are Cartesian */
            if (gdft_pg_adapt(&pg, in->natm, in->z, std, GDFT_PG_TOL, nsh, at, l, nctr, cart || in->cartd, cnt))
                break;
            if (!cart)
                for (t->nadapt = 0; t->nadapt < nirr; t->nadapt++)
                    t->adapted[t->nadapt] = cnt[t->nadapt];
            for (int r = 0; shown && r < nirr; r++)
                fprintf(out, " There are%6d symmetry adapted %sbasis functions of %-3s symmetry.\n", cnt[r],
                    cart ? "cartesian " : "", name[r]);
        }
    }
    fprintf(out, "%6d basis functions,%6d primitive gaussians,%6d cartesian basis functions\n", nbas, nprim, ncart);
    free(at);
}

/* the block of the continuum model with its spheres, in the computing frame and angstrom */
static void print_solvent(FILE *out, const gjf_job *in) {
    static const char *rule = " ------------------------------------------------------------------------------";
    const gjf_solvent *s = in->solvent;
    fprintf(out, "%s\n Polarizable Continuum Model (PCM)\n =================================\n", rule);
    fprintf(out, " Model                : %s.\n", in->cpcm ? "C-PCM" : "PCM");
    fprintf(out, " Atomic radii         : UFF (Universal Force Field).\n");
    fprintf(out, " Polarization charges : Total charges.\n Charge compensation  : None.\n");
    fprintf(out, " Solution method      : On-the-fly selection.\n");
    fprintf(out, " Cavity type          : Scaled VdW (van der Waals Surface) (Alpha=1.100).\n");
    /* names are listed in lower case; Gaussian capitalizes them */
    fprintf(out, " Solvent              : %c%s, Eps=%11.6f Eps(inf)=%11.6f\n%s\n", toupper((unsigned char)s->name[0]),
        s->name + 1, s->eps, s->index * s->index, rule);
    fprintf(out, " Spheres list:\n");
    fprintf(out, " ISph  on   Nord     Re0    Alpha      Xe            Ye            Ze\n");
    for (int a = 0; a < in->natm; a++)
        fprintf(out, "%5d   %-2s%6d%10.4f%7.3f%14.6f%14.6f%14.6f\n", a + 1, g16_symbol(in->z[a]), a + 1,
            gdft_solv_radius(in->z[a]), 1.1, in->xyz[3 * a] / BOHR_ANG, in->xyz[3 * a + 1] / BOHR_ANG,
            in->xyz[3 * a + 2] / BOHR_ANG);
    fprintf(out, "%s\n", rule);
}

void g16_print_system(g16_trace *t, const gdft_job *job) {
    FILE *out = t->out;
    const gjf_job *in = t->in;
    g16_link(t, 202);
    g16_print_geom(out, in, t->frame, job->bl, in->xyz);
    g16_link(t, 301);
    print_basis(t, job);
    int nelec = -in->charge;
    for (int a = 0; a < in->natm; a++)
        if (!in->ghost[a])
            nelec += in->z[a] - in->ncore[a];
    fprintf(out, "%6d alpha electrons%9d beta electrons\n", (nelec + in->mult - 1) / 2, (nelec - in->mult + 1) / 2);
    fprintf(out, "       nuclear repulsion energy %20.10f Hartrees.\n", g16_nn_energy(in, in->xyz));
    print_functional(out, in);
    if (in->solvent)
        print_solvent(out, in);
}

void g16_print_forces(FILE *out, const gjf_job *in, const g16_frame *f, const double *grad) {
    static const char *rule = " -------------------------------------------------------------------";
    double given[3 * GJF_MAXATM];
    g16_frame_back(f, in->natm, grad, 0, given);
    if (!in->nosymm)
        fprintf(out, " ***** Axes restored to original set *****\n");
    fprintf(out, "%s\n Center     Atomic                   Forces (Hartrees/Bohr)\n", rule);
    fprintf(out, " Number     Number              X              Y              Z\n%s\n", rule);
    double big = 0.0, sum = 0.0;
    for (int a = 0; a < in->natm; a++) {
        const double *g = given + 3 * a;
        fprintf(out, "%7d%9d       %15.9f%15.9f%15.9f\n", a + 1, in->z[a], -g[0], -g[1], -g[2]);
        for (int k = 0; k < 3; k++)
            big = fmax(big, fabs(g[k])), sum += g[k] * g[k];
    }
    fprintf(out, "%s\n Cartesian Forces:  Max %15.9f RMS %15.9f\n", rule, big, sqrt(sum / (3 * in->natm)));
}

/* Fortran D exponent, such as 7.11D-02 */
static const char *fortran_real(double x, char *buf, size_t cap) {
    snprintf(buf, cap, "%9.2E", x);
    char *e = strchr(buf, 'E');
    if (e)
        *e = 'D';
    return buf;
}

const char *g16_frac(double x, int digits, char *buf, size_t cap) {
    int exp = 0;
    double frac = fabs(x);
    if (frac > 0.0)
        exp = (int)floor(log10(frac)) + 1, frac /= pow(10.0, exp);
    if (frac >= 1.0 - 0.5 * pow(10.0, -digits))
        frac /= 10.0, exp++;
    snprintf(buf, cap, "%s%.*fD%+03d", x < 0.0 ? "-" : "", digits, frac, exp);
    return buf;
}

/* what is known before the iterations: the orthogonalization and the orbitals of the initial guess */
static void print_guess(const g16_trace *t);

static void print_overlap(const g16_trace *t, const gdft_job *job, const gdft_res *res) {
    FILE *out = t->out;
    const gdft_prop *p = t->prop;
    const int nbas = g16_nbas(t->in, job), nirr = p && p->nirr && t->nadapt == p->nirr ? p->nirr : 0;
    char kept[32], dropped[32];
    fprintf(out, " NBasis=%6d RedAO= T EigKep=%10s  NBF=", nbas, fortran_real(res->s_kept, kept, sizeof(kept)));
    for (int r = 0; r < nirr; r++)
        fprintf(out, "%6d", t->adapted[r]);
    if (!nirr)
        fprintf(out, "%6d", nbas);
    fprintf(out, "\n NBsUse=%6d 1.00D-07 EigRej=%10s NBFU=", (int)res->nmo,
        fortran_real(res->s_dropped, dropped, sizeof(dropped)));
    for (int r = 0; r < nirr; r++) {
        int used = 0;
        for (int i = 0; i < p->nmo; i++)
            used += p->irr[i] == r;
        fprintf(out, "%6d", used);
    }
    if (!nirr)
        fprintf(out, "%6d", (int)res->nmo);
    fprintf(out, "\n");
    print_guess(t);
}

/* the orbital symmetries of the initial guess, which only the first geometry has */
static void print_guess(const g16_trace *t) {
    FILE *out = t->out;
    const gdft_prop *p = t->prop;
    if (t->nstep <= 1 && p && p->nirr && t->nadapt == p->nirr && p->guess && p->guess[0] >= 0) {
        fprintf(out, " Initial guess orbital symmetries:\n");
        const int unres = t->in->unres && p->guess_b && p->guess_b[0] >= 0;
        if (t->in->unres && !unres)
            return;
        g16_print_irreps(out, p, p->guess, unres ? p->guess_b : NULL);
        const int state = g16_state_irr(p, p->guess, unres ? p->guess_b : NULL);
        if (state >= 0)
            fprintf(out, " The electronic state of the initial guess is %d-%s.\n", t->in->mult, p->irr_name[state]);
    }
}

void g16_print_scf(g16_trace *t, const gdft_job *job, const gdft_res *res) {
    FILE *out = t->out;
    const int full = t->in->level != GJF_TERSE;
    g16_link(t, 502);
    if (full) {
        char tol[32], dtol_s[32];
        const double dtol = job->scf_err > 0.0 ? job->scf_err : 2e-4;
        const int maxit = job->scf_maxit > 0 ? job->scf_maxit : GDFT_SCF_MAXIT;
        print_overlap(t, job, res);
        fprintf(out, " Requested convergence on RMS density matrix=%s within %d cycles.\n", fortran_real(dtol, dtol_s, sizeof(dtol_s)) + 1, maxit);
        fprintf(out, " Requested convergence on MAX density matrix=%s within %d cycles.\n", fortran_real(dtol, dtol_s, sizeof(dtol_s)) + 1, maxit);
        fprintf(out, " Requested convergence on             energy=%s.\n", fortran_real(res->scf_etol, tol, sizeof(tol)) + 1);
        fprintf(out, " No special actions if energy rises.\n");
    } else {
        print_guess(t);
    }
    for (int i = 0; i < t->ncycle; i++) {
        char err[32], err2[32];
        fprintf(out, "\n Cycle %3d  Pass 1  IDiag  1:\n E=%18.13f", i + 1, t->energy[i]);
        if (i)
            fprintf(out, "     Delta-E=%22.12f", t->energy[i] - t->energy[i - 1]);
        fprintf(out, "\n RMSDP=%s MaxDP=%s OVMax= 0.00D+00\n",
            fortran_real(t->err[i], err, sizeof(err)), fortran_real(t->err[i], err2, sizeof(err2)));
        fprintf(out, " DIIS: error=%s at cycle %3d\n", err, i + 1);
    }
    t->ncycle = 0;
    if (res->scf_unconv)
        fprintf(out, " >>>>>>>>>> Convergence criterion not met.\n");
    const int is_post = (t->in->func == GJF_CCSDT || t->in->func == GJF_CCSD || t->in->func == GJF_MP3 || t->in->func == GJF_MP4 || t->in->func == GJF_MP4SDQ || t->in->func == GJF_CISD || t->in->func == GJF_QCISD || t->in->func == GJF_QCISDT);
    if (!res->scf_unconv) {
        if (res->e_corr != 0.0)
            fprintf(out, " E(%s) = %15.10f  E_corr = %13.10f\n", g16_method_job(t->in, t->in->unres), res->energy, res->e_corr);
        if (t->in->func == GJF_MP2)
            fprintf(out, " E2 = %15.10f EUMP2 = %18.10f\n", res->e_corr, res->energy);
        else if (t->in->func == GJF_MP3)
            fprintf(out, " E3 = %15.10f EUMP3 = %18.10f\n", res->e_corr, res->energy);
        else if (t->in->func == GJF_MP4 || t->in->func == GJF_MP4SDQ)
            fprintf(out, " E4(SDQ)= %15.10f UMP4(SDQ)= %18.10f\n", res->e_corr, res->energy);
        else if (t->in->func == GJF_CCSDT)
            fprintf(out, " CCSD(T)= %18.10f\n", res->energy);
        else if (t->in->func == GJF_CCSD || t->in->func == GJF_CISD || t->in->func == GJF_QCISD || t->in->func == GJF_QCISDT)
            fprintf(out, " Wavefunction amplitudes converged. E(Corr)= %18.10f\n", res->energy);
    }
    fprintf(out, " SCF Done:  E(%s) = %15.10f     A.U. after %4d cycles\n",
        is_post ? (t->in->rohf ? "ROHF" : t->in->unres ? "UHF"
                                                       : "RHF")
                : g16_method_job(t->in, t->in->rohf ? 2 : t->in->unres),
        is_post ? (res->energy - res->e_corr) : res->energy, res->iters);
    const gdft_prop *p = t->prop;
    const int props = p && p->ke != 0.0;
    if (props) {
        char conv[32];
        fprintf(out, "            NFock=%3d  Conv=%s     -V/T=%7.4f\n", res->iters,
            g16_frac(res->scf_rmsd, 2, conv, sizeof(conv)), 1.0 - res->energy / p->ke);
    }
    if (t->in->unres) {
        /* the orbitals are real, so <Sx>, <Sy> and <L.S> vanish */
        const double sz = 0.5 * (t->in->mult - 1);
        fprintf(out, " <Sx>= 0.0000 <Sy>= 0.0000 <Sz>=%7.4f <S**2>=%7.4f S=%7.4f\n", sz, res->s2,
            sqrt(res->s2 + 0.25) - 0.5);
        fprintf(out, " <L.S>= 0.000000000000E+00\n");
    }
    if (props && t->in->level == GJF_VERBOSE) {
        g16_print_dexp(out, " KE=", p->ke);
        g16_print_dexp(out, " PE=", p->en);
        g16_print_dexp(out, " EE=", res->energy - p->ke - p->en - t->nn);
        fprintf(out, "\n");
    }
    if (t->in->solvent)
        fprintf(out, " Total free energy in solution:\n  with all non electrostatic terms       (a.u.) = %16.8f\n",
            res->energy);
    if (t->in->unres) {
        fprintf(out, " Annihilation of the first spin contaminant:\n");
        fprintf(out, " S**2 before annihilation%11.4f,   after%11.4f\n", res->s2, res->s2a);
    }
    fflush(out);
}

/* one of the two "Ground to excited state" tables */
/* the moments of the singlet states; triplets list zeros, as Gaussian does. Gaussian prints the moments of the
 * derivative operators with the opposite sign of <0|O|n>. */
static void print_dips(FILE *out, const char *name, int vel, const gdft_res *res) {
    fprintf(out, " Ground to excited state transition %s dipole moments (Au):\n", name);
    fprintf(out, "       state          X           Y           Z        Dip. S.      Osc.\n");
    const double sign = vel ? -1.0 : 1.0;
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const double *m = vel ? st->vel : st->dip;
        fprintf(out, "%10d%15.4f%12.4f%12.4f%12.4f%12.4f\n", s + 1, sign * m[0], sign * m[1], sign * m[2],
            m[0] * m[0] + m[1] * m[1] + m[2] * m[2], vel ? st->oscv : st->osc);
    }
}

static void print_row(FILE *out, int state, const double *vals, int cnt, double sign) {
    fprintf(out, "%10d%15.4f", state, sign * vals[0]);
    for (int k = 1; k < cnt; k++)
        fprintf(out, "%12.4f", sign * vals[k]);
}

static void print_rot(FILE *out, const gdft_res *res, int vel) {
    fprintf(out, " Rotatory Strengths (R) in cgs (10**-40 erg-esu-cm/Gauss)\n");
    fprintf(out, vel ? "       state          XX          YY          ZZ    R(velocity)    E-M Angle\n" : "       state          XX          YY          ZZ     R(length)\n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const double *r = vel ? st->rot_vel : st->rot_len;
        const double row[4] = { r[0], r[1], r[2], (r[0] + r[1] + r[2]) / 3.0 };
        print_row(out, s + 1, row, 4, 1.0);
        if (vel)
            fprintf(out, "%12.2f", st->em_angle);
        fprintf(out, "\n");
    }
}

static void print_moms(FILE *out, const gdft_res *res) {
    print_dips(out, "electric", 0, res);
    print_dips(out, "velocity", 1, res);
    fprintf(out, " Ground to excited state transition magnetic dipole moments (Au):\n");
    fprintf(out, "       state          X           Y           Z\n");
    for (int s = 0; s < res->n_ex; s++)
        print_row(out, s + 1, res->states[s].mag, 3, -1.0), fprintf(out, "\n");
    fprintf(out, " Ground to excited state transition velocity quadrupole moments (Au):\n");
    fprintf(out, "       state          XX          YY          ZZ          XY          XZ          YZ\n");
    for (int s = 0; s < res->n_ex; s++)
        print_row(out, s + 1, res->states[s].quad, 6, -1.0), fprintf(out, "\n");
    fprintf(out, " <0|del|b> * <b|rxdel|0> + <0|del|b> * <b|delr+rdel|0>\n");
    print_rot(out, res, 1);
    fprintf(out, " 1/2[<0|r|b>*<b|rxdel|0> + (<0|rxdel|b>*<b|r|0>)*]\n");
    print_rot(out, res, 0);
    fprintf(out, "  1/2[<0|del|b>*<b|r|0> + (<0|r|b>*<b|del|0>)*] (Au)\n");
    fprintf(out, "       state          X           Y           Z        Dip. S.   Osc.(frdel)\n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        double row[5];
        for (int k = 0; k < 3; k++)
            row[k] = -st->dip[k] * st->vel[k];
        row[3] = -(row[0] + row[1] + row[2]);
        row[4] = (2.0 / 3.0) * row[3];
        print_row(out, s + 1, row, 5, 1.0);
        fprintf(out, "\n");
    }
}

void g16_print_states(FILE *out, const gjf_job *in, const gdft_res *res) {
    if (res->prop && res->prop->nirr) {
        fprintf(out, " Making orbital integer symmetry assigments:\n");
        g16_print_orbsym(out, res->prop);
    }
    if (res->has_osc) {
        fprintf(out, "\n");
        print_moms(out, res);
    }
    fprintf(out, "\n Excitation energies and oscillator strengths:\n \n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const double ev = st->ha * HARTREE_EV;
        fprintf(out, " Excited State %3d:      %s-%-6s %.4f eV %7.2f nm", s + 1, st->mult == 3 ? "Triplet" : "Singlet", st->sym,
            ev, EV_NM / ev);
        if (res->has_osc)
            fprintf(out, "  f=%.4f", st->osc);
        fprintf(out, "  <S**2>=%.3f\n", st->mult == 3 ? 2.0 : 0.0);
        for (int k = 0; k < st->ncont; k++) {
            const gdft_excont *c = &st->cont[k];
            fprintf(out, "%8d %s%3d%16.5f\n", c->occ + 1, c->deexc ? "<-" : "->", c->virt + 1, c->coeff);
        }
        if (s == in->root - 1) {
            fprintf(out, " This state for optimization and/or second-order correction.\n");
            fprintf(out, " Total Energy, E(%s) = %15.10f    \n", in->exc == 1 ? "TD-HF/TD-DFT" : "CIS/TDA",
                res->energy + st->ha);
        }
        fprintf(out, " \n");
    }
}

void g16_print_scf_error(FILE *out) {
    static const char *rule = " SCF Error SCF Error SCF Error SCF Error SCF Error SCF Error SCF Error SCF Error";
    fprintf(out, "%s\n    SCF has not converged.  Gradients and post-SCF results would be GARBAGE!!\n%s\n", rule, rule);
}

void g16_on_td_js(int step, int iter, int nroot, double e1_ev, double err) {
#ifdef __EMSCRIPTEN__
    rw_on_td_js(step, iter, nroot, e1_ev, err);
#else
    (void)step, (void)iter, (void)nroot, (void)e1_ev, (void)err;
#endif
}
void g16_on_freq(void *ctx, int done, int total) {
    const g16_trace *t = ctx;
#ifdef __EMSCRIPTEN__
    rw_on_freq_js(t->nstep + 1, done, total);
#else
    if (t && t->out && t->in && t->in->level == GJF_VERBOSE && total > 0 && done > 0) {
        if (done == 1)
            fprintf(t->out, " (Enter %s/l1002.exe)\n", t->exe ? t->exe : "g16");
        fprintf(t->out, " CPHF perturbation %4d / %4d completed.\n", done, total);
        if (done == total)
            fprintf(t->out, " Leave Link 1002\n");
        fflush(t->out);
    }
#endif
}
void g16_on_cphf(void *ctx, int phase, int iter, double err, double tol, int conv, int total) {
    (void)ctx;
#ifdef __EMSCRIPTEN__
    rw_on_cphf_js(phase, iter, err, tol, conv, total);
#else
    (void)phase, (void)iter, (void)err, (void)tol, (void)conv, (void)total;
#endif
}
void g16_on_cycle(void *ctx, int cycle, double energy, double err) {
    g16_trace *t = ctx;
#ifdef __EMSCRIPTEN__
    rw_on_scf_js(t->nstep + 1, cycle, energy, err);
    if (t->in->level != GJF_VERBOSE)
        return;
#endif
    if (cycle < 1 || cycle > G16_MAXCYC)
        return;
    t->energy[cycle - 1] = energy, t->err[cycle - 1] = err, t->ncycle = cycle;
}

void g16_on_step(void *ctx, const gdft_opt_step *s) {
    g16_trace *t = ctx;
    /* the first geometry of a run is already printed ahead of the basis */
    if (t->nstep++) {
        g16_link(t, 202);
        g16_print_geom(t->out, t->in, t->frame, t->bl, s->xyz);
        t->nn = g16_nn_energy(t->in, s->xyz);
    }
    g16_print_scf(t, t->job, s->res);
    if (s->scf_unconv)
        return;
    if (t->in->exc) {
        const gdft_res res = { .energy = s->energy, .states = (gdft_state *)s->states, .n_ex = s->n_ex, .has_osc = s->has_osc, .prop = (gdft_prop *)t->prop };
        g16_link(t, 914);
        g16_print_td_iters(t, s->res);
        g16_print_states(t->out, t->in, &res);
    }
    if (t->nstep == 1 && t->prop)
        g16_link(t, 601), g16_print_pop(t->out, t->in, t->prop, g16_nn_energy(t->in, s->xyz));
    g16_link(t, 716);
    g16_print_forces(t->out, t->in, t->frame, s->grad);
    g16_link(t, 103);
    g16_print_berny(t->out, t->in->level != GJF_TERSE, s);
    fflush(t->out);
#ifdef __EMSCRIPTEN__
    rw_on_opt_js(s->step, s->maxstep, s->energy, s->fmax, s->frms, s->converged);
#endif
}

static void print_duration(FILE *out, const char *label, double sec) {
    const long whole = (long)sec;
    fprintf(out, " %s:    %4ld days %2ld hours %2ld minutes %4.1f seconds.\n", label, whole / 86400,
        whole / 3600 % 24, whole / 60 % 60, sec - (double)(whole / 60 * 60));
}

void g16_print_times(FILE *out, double cpu, double wall) {
    print_duration(out, "Job cpu time", cpu);
    print_duration(out, "Elapsed time", wall);
}

void g16_print_end(FILE *out, int failed, const char *exe) {
    char date[64];
    const time_t now = time(NULL);
    struct tm tm;
    localtime_r(&now, &tm);
    strftime(date, sizeof(date), "%a %b %e %H:%M:%S %Y", &tm);
    if (failed)
        fprintf(out, " Error termination via Lnk1e in %s at %s.\n", exe, date);
    else
        fprintf(out, " Normal termination of Gaussian 16 at %s.\n", date);
}
