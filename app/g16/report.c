/* Gaussian 16 layout of the log sections; only computed quantities are printed. */
#include "g16.h"
#include <math.h>
#include <string.h>
#include <time.h>

#define BOHR_ANG 1.8897261246257702
#define HARTREE_EV 27.211386245988
#define EV_NM 1239.841984

static const char *const GRAD_RULE = " GradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGrad";

/* text between two rules of dashes as wide as it, wrapped at 70 columns */
static void print_boxed(FILE *out, const char *text) {
    static const char *dashes = "----------------------------------------------------------------------";
    const int len = (int)strlen(text), width = len < 70 ? len : 70;
    fprintf(out, " %.*s\n", width, dashes);
    for (int i = 0; i < len; i += 70) fprintf(out, " %.70s\n", text + i);
    fprintf(out, " %.*s\n", width, dashes);
}

static double nuclear_repulsion(const gjf_job *in) {
    double e = 0.0;
    for (int a = 0; a < in->natm; a++)
        for (int b = 0; b < a; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++) r2 += pow(in->xyz[3 * a + k] - in->xyz[3 * b + k], 2);
            e += in->z[a] * in->z[b] / sqrt(r2);
        }
    return e;
}

void g16_print_header(FILE *out, const gjf_job *in) {
    for (const char *s = in->link0; *s; s += strcspn(s, "\n") + 1) fprintf(out, " %.*s\n", (int)strcspn(s, "\n"), s);
    if (in->nproc) fprintf(out, " Will use up to %4d processors via shared memory.\n", in->nproc);
    print_boxed(out, in->route);
    if (in->geom != GJF_GEOM_ALL) print_boxed(out, in->title);
    fprintf(out, " Charge =%3d Multiplicity =%2d\n", in->charge, in->mult);
}

void g16_print_system(FILE *out, const gjf_job *in) {
    if (in->level != GJF_TERSE) g16_print_geom(out, in, in->xyz);
    int nelec = -in->charge;
    for (int a = 0; a < in->natm; a++) nelec += in->z[a];
    fprintf(out, " Standard basis: %s (5D, 7F)\n", in->label);
    fprintf(out, "%6d alpha electrons%9d beta electrons\n", nelec / 2, nelec / 2);
    fprintf(out, "       nuclear repulsion energy %20.10f Hartrees.\n", nuclear_repulsion(in));
}

void g16_print_geom(FILE *out, const gjf_job *in, const double *xyz) {
    static const char *rule = " ---------------------------------------------------------------------";
    fprintf(out, "                          Input orientation:                          \n%s\n", rule);
    fprintf(out, " Center     Atomic      Atomic             Coordinates (Angstroms)\n");
    fprintf(out, " Number     Number       Type             X           Y           Z\n%s\n", rule);
    for (int a = 0; a < in->natm; a++)
        fprintf(out, "%7d%11d%12d    %12.6f%12.6f%12.6f\n", a + 1, in->z[a], 0, xyz[3 * a] / BOHR_ANG,
                xyz[3 * a + 1] / BOHR_ANG, xyz[3 * a + 2] / BOHR_ANG);
    fprintf(out, "%s\n", rule);
}

void g16_print_forces(FILE *out, const gjf_job *in, const double *grad) {
    static const char *rule = " -------------------------------------------------------------------";
    fprintf(out, "%s\n Center     Atomic                   Forces (Hartrees/Bohr)\n", rule);
    fprintf(out, " Number     Number              X              Y              Z\n%s\n", rule);
    double big = 0.0, sum = 0.0;
    for (int a = 0; a < in->natm; a++) {
        const double *g = grad + 3 * a;
        fprintf(out, "%7d%9d       %15.9f%15.9f%15.9f\n", a + 1, in->z[a], -g[0], -g[1], -g[2]);
        for (int k = 0; k < 3; k++) big = fmax(big, fabs(g[k])), sum += g[k] * g[k];
    }
    fprintf(out, "%s\n Cartesian Forces:  Max %15.9f RMS %15.9f\n", rule, big, sqrt(sum / (3 * in->natm)));
}

/* Fortran D exponent, such as 7.11D-02 */
static const char *fortran_real(double x, char *buf, size_t cap) {
    snprintf(buf, cap, "%9.2E", x);
    char *e = strchr(buf, 'E');
    if (e) *e = 'D';
    return buf;
}

void g16_print_scf(g16_trace *t, double energy, int iters, int unconv) {
    for (int i = 0; i < t->ncycle; i++) {
        char err[32];
        fprintf(t->out, "\n Cycle %3d  Pass 1:\n E=%18.13f\n", i + 1, t->energy[i]);
        if (i) fprintf(t->out, "     Delta-E=%22.12f\n", t->energy[i] - t->energy[i - 1]);
        fprintf(t->out, " DIIS: error=%s at cycle %3d\n", fortran_real(t->err[i], err, sizeof(err)), i + 1);
    }
    t->ncycle = 0;
    if (unconv) fprintf(t->out, " >>>>>>>>>> Convergence criterion not met.\n");
    fprintf(t->out, " SCF Done:  E(%s) = %15.10f     A.U. after %4d cycles\n", g16_method(t->in->func), energy, iters);
}

/* one of the two "Ground to excited state" tables */
/* the moments of the singlet states; triplets list zeros, as Gaussian does */
static void print_moms(FILE *out, const char *name, int vel, const gdft_res *res) {
    fprintf(out, " Ground to excited state transition %s dipole moments (Au):\n", name);
    fprintf(out, "       state          X           Y           Z        Dip. S.      Osc.\n");
    /* Gaussian prints the velocity moments with the opposite sign of <0|nabla|n> */
    const float sign = vel ? -1.0f : 1.0f;
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const float *m = vel ? st->vel : st->dip;
        fprintf(out, "%10d%15.4f%12.4f%12.4f%12.4f%12.4f\n", s + 1, sign * m[0], sign * m[1], sign * m[2],
                m[0] * m[0] + m[1] * m[1] + m[2] * m[2], vel ? st->oscv : st->osc);
    }
}

void g16_print_states(FILE *out, const gjf_job *in, const gdft_res *res) {
    if (res->has_osc) {
        fprintf(out, "\n");
        print_moms(out, "electric", 0, res);
        print_moms(out, "velocity", 1, res);
    }
    fprintf(out, "\n Excitation energies and oscillator strengths:\n \n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const double ev = st->ha * HARTREE_EV;
        fprintf(out, " Excited State %3d:      %s-?Sym    %.4f eV %7.2f nm", s + 1, st->mult == 3 ? "Triplet" : "Singlet",
                ev, EV_NM / ev);
        if (res->has_osc) fprintf(out, "  f=%.4f", st->osc);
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

void g16_on_cycle(void *ctx, int cycle, double energy, double err) {
    g16_trace *t = ctx;
    if (cycle < 1 || cycle > G16_MAXCYC) return;
    t->energy[cycle - 1] = energy, t->err[cycle - 1] = err, t->ncycle = cycle;
}

static void print_check(FILE *out, const char *name, double value, double limit) {
    fprintf(out, " %-20s%13.6f%13.6f     %s\n", name, value, limit, value < limit ? "YES" : "NO ");
}

void g16_on_step(void *ctx, const gdft_opt_step *s) {
    g16_trace *t = ctx;
    /* the first geometry of a run is already printed ahead of the basis */
    if (t->nstep++ && t->in->level != GJF_TERSE) g16_print_geom(t->out, t->in, s->xyz);
    g16_print_scf(t, s->energy, s->iters, s->scf_unconv);
    if (s->scf_unconv) return;
    if (t->in->exc) {
        const gdft_res res = {.energy = s->energy, .states = (gdft_state *)s->states, .n_ex = s->n_ex,
                              .has_osc = s->has_osc};
        g16_print_states(t->out, t->in, &res);
    }
    g16_print_forces(t->out, t->in, s->grad);
    fprintf(t->out, "\n%s\n Step number %3d out of a maximum of %4d\n", GRAD_RULE, s->step, s->maxstep);
    fprintf(t->out, "         Item               Value     Threshold  Converged?\n");
    print_check(t->out, "Maximum Force", s->fmax, GDFT_OPT_FMAX);
    print_check(t->out, "RMS     Force", s->frms, GDFT_OPT_FRMS);
    print_check(t->out, "Maximum Displacement", s->dmax, GDFT_OPT_DMAX);
    print_check(t->out, "RMS     Displacement", s->drms, GDFT_OPT_DRMS);
    fprintf(t->out, "%s\n\n", GRAD_RULE);
    fflush(t->out);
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
