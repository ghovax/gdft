/* Gaussian 16 layout of the log sections; only computed quantities are printed. */
#include "g16.h"
#include "build_id.h"
#include <unistd.h>
#include <limits.h>
#include <math.h>
#include <stdlib.h>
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

double g16_nn_energy(const gjf_job *in, const double *xyz) {
    double e = 0.0;
    for (int a = 0; a < in->natm; a++)
        for (int b = 0; b < a; b++) {
            double r2 = 0.0;
            for (int k = 0; k < 3; k++) r2 += pow(xyz[3 * a + k] - xyz[3 * b + k], 2);
            e += in->z[a] * in->z[b] / sqrt(r2);
        }
    return e;
}

void g16_print_banner(FILE *out, const char *exe, const char *ipath, const char *opath, const char *scratch) {
    char in[PATH_MAX] = "-", dir[PATH_MAX] = ".", full[PATH_MAX], date[32] = "";
    if (ipath && !realpath(ipath, in)) snprintf(in, sizeof(in), "%s", ipath);
    const char *slash = strrchr(scratch, '/');
    if (slash) snprintf(dir, sizeof(dir), "%.*s", (int)(slash - scratch), scratch);
    if (!realpath(dir, full)) snprintf(full, sizeof(full), "%s", dir);
    const time_t now = time(NULL);
    struct tm tm;
    if (localtime_r(&now, &tm)) strftime(date, sizeof(date), "%e-%b-%Y", &tm);
    fprintf(out, " Entering Gaussian System, Link 0=%s\n", exe);
    if (ipath) fprintf(out, " Input=%s\n Output=%s\n", ipath, opath);
    fprintf(out, " Initial command:\n %s \"%s\" -scrdir=\"%s/\"\n", exe, in, full);
    fprintf(out, " Entering Link 1 = %s PID=%10ld.\n  \n", exe, (long)getpid());
    static const char *rule = " ******************************************";
    fprintf(out, "%s\n Gaussian 16:  %s %s\n                %s \n%s\n", rule, G16_BUILD, G16_BUILD_DATE, date, rule);
}

void g16_print_header(FILE *out, const gjf_job *in) {
    for (const char *s = in->link0; *s; s += strcspn(s, "\n") + 1) fprintf(out, " %.*s\n", (int)strcspn(s, "\n"), s);
    if (in->nproc) fprintf(out, " Will use up to %4d processors via shared memory.\n", in->nproc);
    print_boxed(out, in->route);
    if (in->geom != GJF_GEOM_ALL) print_boxed(out, in->title);
    fprintf(out, " Charge =%3d Multiplicity =%2d\n", in->charge, in->mult);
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
        for (int b = first + 1; b < first + 5 && b < in->natm; b++) fprintf(out, "%11d", b + 1);
        fprintf(out, "\n");
        for (int a = first; a < in->natm; a++) {
            fprintf(out, "%6d  %-2s", a + 1, g16_symbol(in->z[a]));
            for (int b = first; b < first + 5 && b <= a; b++) {
                double r2 = 0.0;
                for (int k = 0; k < 3; k++) r2 += pow(xyz[3 * a + k] - xyz[3 * b + k], 2);
                fprintf(out, "%11.6f", sqrt(r2) / BOHR_ANG);
            }
            fprintf(out, "\n");
        }
    }
}

/* Hill order, as in "C2H6O" */
static void print_stoich(FILE *out, const gjf_job *in) {
    int cnt[128] = {0}, carbon = 0;
    for (int a = 0; a < in->natm; a++) cnt[in->z[a]]++, carbon |= in->z[a] == 6;
    fprintf(out, " Stoichiometry    ");
    if (carbon) {
        const int lead[2] = {6, 1};
        for (int k = 0; k < 2; k++) {
            if (cnt[lead[k]]) fprintf(out, "%s", g16_symbol(lead[k]));
            if (cnt[lead[k]] > 1) fprintf(out, "%d", cnt[lead[k]]);
            cnt[lead[k]] = 0;
        }
    }
    for (;;) {
        int best = 0;
        for (int z = 1; z < 128; z++)
            if (cnt[z] && (!best || strcmp(g16_symbol(z), g16_symbol(best)) < 0)) best = z;
        if (!best) break;
        fprintf(out, "%s", g16_symbol(best));
        if (cnt[best] > 1) fprintf(out, "%d", cnt[best]);
        cnt[best] = 0;
    }
    if (in->charge) fprintf(out, "(%d%c)", abs(in->charge), in->charge > 0 ? '+' : '-');
    if (in->mult > 1) fprintf(out, "(%d)", in->mult);
    fprintf(out, "\n");
}

void g16_print_geom(FILE *out, const gjf_job *in, const g16_frame *f, const gdft_blas *bl, const double *xyz) {
    const int full = in->level != GJF_TERSE;
    double given[3 * GJF_MAXATM];
    g16_frame_back(f, in->natm, xyz, 1, given);
    float now[3 * GJF_MAXATM], ghz[3] = {0.0f, 0.0f, 0.0f};
    for (int i = 0; i < 3 * in->natm; i++) now[i] = (float)xyz[i];
    gdft_pg pg;
    if (gdft_pg_find(in->natm, in->z, now, bl, GDFT_PG_TOL, &pg)) pg = f->pg;
    if (full) print_table(out, in, "Input", given);
    print_dists(out, in, given);
    if (in->nosymm) {
        fprintf(out, " Symmetry turned off by external request.\n");
        if (full) print_stoich(out, in);
        fprintf(out, " Framework group  C1[X]\n Deg. of freedom%6d\n", in->natm > 2 ? 3 * in->natm - 6 : 1);
        if (full) fprintf(out, "%-34s%-8sNOp%4d\n", " Full point group", "C1", 1);
    } else {
        if (full) print_stoich(out, in);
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
            if (el->z != in->z[a] || strcmp(el->basis, job->basis)) continue;
            for (int s = 0; s < el->nshell; s++) nbas += (2 * el->shs[s].l + 1) * el->shs[s].nctr;
        }
    return nbas;
}

/* basis function counts, with the symmetry adapted ones of every irrep */
static void print_basis(FILE *out, const gjf_job *in, const g16_frame *f, const gdft_job *job) {
    enum { SHS = 64 * GJF_MAXATM };
    int *at = malloc(3 * SHS * sizeof(int));
    float std[3 * GJF_MAXATM];
    if (!at) return;
    int *l = at + SHS, *nctr = l + SHS, nsh = 0, nbas = 0, nprim = 0, ncart = 0;
    for (int a = 0; a < in->natm; a++) {
        for (int e = 0; e < job->nelem; e++) {
            const gdft_elem *el = &job->elems[e];
            if (el->z != in->z[a] || strcmp(el->basis, job->basis)) continue;
            for (int s = 0; s < el->nshell && nsh < SHS; s++, nsh++) {
                const gdft_sh *sh = &el->shs[s];
                const int cart = (sh->l + 1) * (sh->l + 2) / 2;
                at[nsh] = a, l[nsh] = sh->l, nctr[nsh] = sh->nctr;
                nbas += sh->nctr * (2 * sh->l + 1), ncart += sh->nctr * cart, nprim += sh->nprim * cart;
            }
            break;
        }
        /* the standard frame of the group found for this geometry */
        for (int i = 0; i < 3; i++) {
            float val = 0.0f;
            for (int k = 0; k < 3; k++) val += f->pg.rot[3 * i + k] * ((float)in->xyz[3 * a + k] - f->pg.ctr[k]);
            std[3 * a + i] = val;
        }
    }
    /* the group of oriented coordinates may sit at another origin than the input one */
    gdft_pg pg;
    float now[3 * GJF_MAXATM];
    for (int i = 0; i < 3 * in->natm; i++) now[i] = (float)in->xyz[i];
    if (in->level != GJF_TERSE) {
        fprintf(out, " Standard basis: %s (5D, 7F)\n", in->label);
        if (!in->nosymm && !gdft_pg_find(in->natm, in->z, now, job->bl, GDFT_PG_TOL, &pg)) {
            for (int a = 0; a < in->natm; a++)
                for (int i = 0; i < 3; i++) {
                    float val = 0.0f;
                    for (int k = 0; k < 3; k++) val += pg.rot[3 * i + k] * (now[3 * a + k] - pg.ctr[k]);
                    std[3 * a + i] = val;
                }
            char name[GDFT_PG_ABEL][4];
            int chi[GDFT_PG_ABEL][GDFT_PG_ABEL], cnt[GDFT_PG_ABEL];
            const int nirr = gdft_pg_irreps(&pg, name, chi);
            for (int cart = 1; cart >= 0; cart--) {
                if (gdft_pg_adapt(&pg, in->natm, in->z, std, GDFT_PG_TOL, nsh, at, l, nctr, cart, cnt)) break;
                for (int r = 0; r < nirr; r++)
                    fprintf(out, " There are%6d symmetry adapted %sbasis functions of %-3s symmetry.\n", cnt[r],
                            cart ? "cartesian " : "", name[r]);
            }
        }
    }
    fprintf(out, "%6d basis functions,%6d primitive gaussians,%6d cartesian basis functions\n", nbas, nprim, ncart);
    free(at);
}

void g16_print_system(FILE *out, const gjf_job *in, const g16_frame *f, const gdft_job *job) {
    g16_print_geom(out, in, f, job->bl, in->xyz);
    print_basis(out, in, f, job);
    int nelec = -in->charge;
    for (int a = 0; a < in->natm; a++) nelec += in->z[a];
    fprintf(out, "%6d alpha electrons%9d beta electrons\n", nelec / 2, nelec / 2);
    fprintf(out, "       nuclear repulsion energy %20.10f Hartrees.\n", g16_nn_energy(in, in->xyz));
}

void g16_print_forces(FILE *out, const gjf_job *in, const g16_frame *f, const double *grad) {
    static const char *rule = " -------------------------------------------------------------------";
    double given[3 * GJF_MAXATM];
    g16_frame_back(f, in->natm, grad, 0, given);
    if (!in->nosymm) fprintf(out, " ***** Axes restored to original set *****\n");
    fprintf(out, "%s\n Center     Atomic                   Forces (Hartrees/Bohr)\n", rule);
    fprintf(out, " Number     Number              X              Y              Z\n%s\n", rule);
    double big = 0.0, sum = 0.0;
    for (int a = 0; a < in->natm; a++) {
        const double *g = given + 3 * a;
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
/* the moments of the singlet states; triplets list zeros, as Gaussian does. Gaussian prints the moments of the
 * derivative operators with the opposite sign of <0|O|n>. */
static void print_dips(FILE *out, const char *name, int vel, const gdft_res *res) {
    fprintf(out, " Ground to excited state transition %s dipole moments (Au):\n", name);
    fprintf(out, "       state          X           Y           Z        Dip. S.      Osc.\n");
    const float sign = vel ? -1.0f : 1.0f;
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const float *m = vel ? st->vel : st->dip;
        fprintf(out, "%10d%15.4f%12.4f%12.4f%12.4f%12.4f\n", s + 1, sign * m[0], sign * m[1], sign * m[2],
                m[0] * m[0] + m[1] * m[1] + m[2] * m[2], vel ? st->oscv : st->osc);
    }
}

static void print_row(FILE *out, int state, const float *vals, int cnt, float sign) {
    fprintf(out, "%10d%15.4f", state, sign * vals[0]);
    for (int k = 1; k < cnt; k++) fprintf(out, "%12.4f", sign * vals[k]);
}

static void print_rot(FILE *out, const gdft_res *res, int vel) {
    fprintf(out, " Rotatory Strengths (R) in cgs (10**-40 erg-esu-cm/Gauss)\n");
    fprintf(out, vel ? "       state          XX          YY          ZZ    R(velocity)    E-M Angle\n"
                     : "       state          XX          YY          ZZ     R(length)\n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        const float *r = vel ? st->rot_vel : st->rot_len;
        const float row[4] = {r[0], r[1], r[2], (r[0] + r[1] + r[2]) / 3.0f};
        print_row(out, s + 1, row, 4, 1.0f);
        if (vel) fprintf(out, "%12.2f", st->em_angle);
        fprintf(out, "\n");
    }
}

static void print_moms(FILE *out, const gdft_res *res) {
    print_dips(out, "electric", 0, res);
    print_dips(out, "velocity", 1, res);
    fprintf(out, " Ground to excited state transition magnetic dipole moments (Au):\n");
    fprintf(out, "       state          X           Y           Z\n");
    for (int s = 0; s < res->n_ex; s++) print_row(out, s + 1, res->states[s].mag, 3, -1.0f), fprintf(out, "\n");
    fprintf(out, " Ground to excited state transition velocity quadrupole moments (Au):\n");
    fprintf(out, "       state          XX          YY          ZZ          XY          XZ          YZ\n");
    for (int s = 0; s < res->n_ex; s++) print_row(out, s + 1, res->states[s].quad, 6, -1.0f), fprintf(out, "\n");
    fprintf(out, " <0|del|b> * <b|rxdel|0> + <0|del|b> * <b|delr+rdel|0>\n");
    print_rot(out, res, 1);
    fprintf(out, " 1/2[<0|r|b>*<b|rxdel|0> + (<0|rxdel|b>*<b|r|0>)*]\n");
    print_rot(out, res, 0);
    fprintf(out, "  1/2[<0|del|b>*<b|r|0> + (<0|r|b>*<b|del|0>)*] (Au)\n");
    fprintf(out, "       state          X           Y           Z        Dip. S.   Osc.(frdel)\n");
    for (int s = 0; s < res->n_ex; s++) {
        const gdft_state *st = &res->states[s];
        float row[5];
        for (int k = 0; k < 3; k++) row[k] = -st->dip[k] * st->vel[k];
        row[3] = -(row[0] + row[1] + row[2]);
        row[4] = (2.0f / 3.0f) * row[3];
        print_row(out, s + 1, row, 5, 1.0f);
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
    if (t->nstep++) g16_print_geom(t->out, t->in, t->frame, t->bl, s->xyz);
    g16_print_scf(t, s->energy, s->iters, s->scf_unconv);
    if (s->scf_unconv) return;
    if (t->in->exc) {
        const gdft_res res = {.energy = s->energy, .states = (gdft_state *)s->states, .n_ex = s->n_ex,
                              .has_osc = s->has_osc, .prop = (gdft_prop *)t->prop};
        g16_print_states(t->out, t->in, &res);
    }
    if (t->nstep == 1 && t->prop) g16_print_pop(t->out, t->in, t->prop, g16_nn_energy(t->in, s->xyz));
    g16_print_forces(t->out, t->in, t->frame, s->grad);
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
