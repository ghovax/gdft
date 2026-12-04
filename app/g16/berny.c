/* The optimizer's blocks in Gaussian's layout: parameter tables and the Berny step. */
#include "g16.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define BOHR_ANG 1.8897261246257702
#define PI 3.14159265358979323846

enum { COLS = 5 };

static const char *const RULE = " GradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGradGrad";
static const char *const DASHES = " --------------------------------------------------------------------------------";

typedef struct {
    char name[16], def[64];
} label_t;

/* names are numbered per coordinate type, as R1, R2, A1 */
static label_t *make_labels(const gdft_coord *crd, int nq) {
    label_t *l = calloc((size_t)nq, sizeof(*l));
    if (!l)
        return NULL;
    int count[GDFT_IC_CART] = { 0 };
    for (int i = 0; i < nq; i++) {
        const int *at = crd[i].at;
        if (crd[i].kind == GDFT_IC_CART) {
            snprintf(l[i].name, sizeof(l[i].name), "%c%d", 'X' + at[1], at[0] + 1);
            snprintf(l[i].def, sizeof(l[i].def), "%c(%d)", 'X' + at[1], at[0] + 1);
            continue;
        }
        snprintf(l[i].name, sizeof(l[i].name), "%c%d", "RALD"[crd[i].kind], ++count[crd[i].kind]);
        if (crd[i].kind == GDFT_IC_BOND)
            snprintf(l[i].def, sizeof(l[i].def), "R(%d,%d)", at[0] + 1, at[1] + 1);
        else if (crd[i].kind == GDFT_IC_ANGLE)
            snprintf(l[i].def, sizeof(l[i].def), "A(%d,%d,%d)", at[0] + 1, at[1] + 1, at[2] + 1);
        else if (crd[i].kind == GDFT_IC_LIN)
            /* the two components follow each other; no fourth atom defines their planes */
            snprintf(l[i].def, sizeof(l[i].def), "L(%d,%d,%d,0,-%d)", at[0] + 1, at[1] + 1, at[2] + 1,
                2 - (count[GDFT_IC_LIN] & 1));
        else
            snprintf(l[i].def, sizeof(l[i].def), "D(%d,%d,%d,%d)", at[0] + 1, at[1] + 1, at[2] + 1, at[3] + 1);
    }
    return l;
}

/* a linear bend is printed as an angle near 180 degrees, which reverses its sense */
static double sense(const gdft_coord *c) { return c->kind == GDFT_IC_LIN ? -1.0 : 1.0; }

static double value_of(const gdft_coord *c, double q) { return c->kind == GDFT_IC_LIN ? PI - q : q; }

/* F10.4 with the trailing zeros blanked */
static void trimmed(double x, char *buf, size_t cap) {
    snprintf(buf, cap, "%10.4f", x);
    for (size_t k = strlen(buf); k > 2 && buf[k - 1] == '0' && buf[k - 2] != '.'; k--)
        buf[k - 1] = ' ';
}

/* values in angstrom and degrees; grad is null before the first gradient */
static void print_table(FILE *out, const char *title, const label_t *l, const gdft_coord *crd, int nq, const double *q,
    const double *grad) {
    fprintf(out, "                           ----------------------------\n");
    fprintf(out, "                           !%s!\n", title);
    fprintf(out, "                           ! (Angstroms and Degrees)  !\n");
    fprintf(out, " --------------------------                            --------------------------\n");
    fprintf(out, " ! Name  Definition              Value          Derivative Info.                !\n%s\n", DASHES);
    for (int i = 0; i < nq; i++) {
        const int length = crd[i].kind == GDFT_IC_BOND || crd[i].kind == GDFT_IC_CART;
        char val[32], der[48] = "estimate D2E/DX2";
        trimmed(value_of(&crd[i], q[i]) * (length ? 1.0 / BOHR_ANG : 180.0 / PI), val, sizeof(val));
        if (grad) {
            char slope[32];
            trimmed(-sense(&crd[i]) * grad[i], slope, sizeof(slope));
            snprintf(der, sizeof(der), "-DE/DX =%s", slope);
        }
        fprintf(out, " ! %-6s%-20s%s         %-32s!\n", l[i].name, l[i].def, val, der);
    }
    fprintf(out, "%s\n", DASHES);
}

int g16_print_start(FILE *out, const gdft_job *job) {
    const int nq = gdft_opt_coords(job, 0, NULL, NULL);
    if (nq <= 0)
        return -1;
    gdft_coord *crd = malloc((size_t)nq * sizeof(*crd));
    double *q = malloc((size_t)nq * sizeof(*q));
    label_t *l = NULL;
    const int ok = crd && q && gdft_opt_coords(job, nq, crd, q) == nq && (l = make_labels(crd, nq));
    if (ok) {
        const int maxit = job->opt_maxit > 0 ? job->opt_maxit : GDFT_OPT_MAXIT;
        fprintf(out, " \n%s\n Berny optimization.\n Initialization pass.\n", RULE);
        print_table(out, "    Initial Parameters    ", l, crd, nq, q, NULL);
        fprintf(out, " Number of steps in this run=%7d maximum allowed number of steps=%7d.\n%s\n\n", maxit, maxit, RULE);
    }
    free(crd), free(q), free(l);
    return ok ? 0 : -1;
}

/* Fortran D exponent with the given number of decimals */
static const char *d_form(double x, int dec, char *buf, size_t cap) {
    snprintf(buf, cap, "% .*E", dec, x);
    char *e = strchr(buf, 'E');
    if (e)
        *e = 'D';
    return buf;
}

/* lower triangle of the model Hessian in blocks of five columns */
static void print_hess(FILE *out, const label_t *l, int nq, const double *hess) {
    fprintf(out, " The second derivative matrix:\n");
    for (int first = 0; first < nq; first += COLS) {
        fprintf(out, "%26s", "");
        for (int j = first; j < first + COLS && j < nq; j++)
            fprintf(out, "%-10s", l[j].name);
        fprintf(out, "\n");
        for (int i = first; i < nq; i++) {
            fprintf(out, "%11s%-10s", "", l[i].name);
            for (int j = first; j < first + COLS && j <= i; j++)
                fprintf(out, "%10.5f", hess[i * nq + j]);
            fprintf(out, "\n");
        }
    }
}

static void print_model(FILE *out, const label_t *l, const gdft_opt_step *s) {
    const gdft_opt_model *m = s->model;
    char a[32], b[32], c[32];
    if (s->step == 1)
        fprintf(out, " Second derivative matrix not updated -- first step.\n");
    if (m->depred != 0.0)
        fprintf(out, " DE=%10s DEPred=%s R=%s\n", d_form(m->de, 2, a, sizeof(a)), d_form(m->depred, 2, b, sizeof(b)),
            d_form(m->de / m->depred, 2, c, sizeof(c)));
    print_hess(out, l, m->nq, m->hess);
    for (int i = 0; i < m->neig; i++) {
        if (i % COLS == 0)
            fprintf(out, "%s     Eigenvalues --- ", i ? "\n" : "");
        fprintf(out, "%10.5f", m->eig[i]);
    }
    if (m->neig)
        fprintf(out, "\n");
    if (m->lambda != 0.0 && m->neig)
        fprintf(out, " RFO step:  Lambda=%s EMin=%s\n", d_form(m->lambda, 8, a, sizeof(a)),
            d_form(m->eig[0], 8, b, sizeof(b)));
    if (s->step == 1)
        fprintf(out, " Linear search not attempted -- first point.\n");
    if (m->scale < 1.0)
        fprintf(out, " Maximum step size (%8.3f) exceeded in Quadratic search.\n    -- Step size scaled by%8.3f\n",
            m->trust, m->scale);
    for (int i = 0; i < m->nbx; i++)
        fprintf(out, " Iteration%3d RMS(Cart)=%12.8f RMS(Int)=%12.8f\n", i + 1, m->bx_cart[i], m->bx_int[i]);
    fprintf(out, " Variable       Old X    -DE/DX   Delta X   Delta X   Delta X     New X\n");
    fprintf(out, "                                 (Linear)    (Quad)   (Total)\n");
    for (int i = 0; i < m->nq; i++) {
        const double sg = sense(&m->crd[i]), old = value_of(&m->crd[i], m->q[i]), step = sg * m->dq[i];
        /* no linear search is made, so the whole step is the quadratic one */
        fprintf(out, "    %-6s%11.5f%10.5f%10.5f%10.5f%10.5f%10.5f\n", l[i].name, old, -sg * m->grad[i], 0.0, step, step,
            old + step);
    }
}

static void print_check(FILE *out, const char *name, double value, double limit) {
    fprintf(out, " %-20s%13.6f%13.6f     %s\n", name, value, limit, value < limit ? "YES" : "NO ");
}

void g16_print_berny(FILE *out, int full, const gdft_opt_step *s) {
    const gdft_opt_model *m = s->model;
    label_t *l = m ? make_labels(m->crd, m->nq) : NULL;
    char a[32];
    fprintf(out, "\n%s\n Berny optimization.\n", RULE);
    if (l) {
        double big = 0.0, sum = 0.0;
        for (int i = 0; i < m->nq; i++)
            big = fmax(big, fabs(m->grad[i])), sum += (double)m->grad[i] * m->grad[i];
        fprintf(out, " Internal  Forces:  Max %15.9f RMS %15.9f\n", big, sqrt(sum / m->nq));
    }
    fprintf(out, " Search for a local minimum.\n Step number %3d out of a maximum of %4d\n", s->step, s->maxstep);
    if (l && full) {
        fprintf(out, " All quantities printed in internal units (Hartrees-Bohrs-Radians)\n");
        print_model(out, l, s);
    }
    fprintf(out, "         Item               Value     Threshold  Converged?\n");
    const double oc = s->opt_conv > 0.0 ? s->opt_conv : 1.0;
    print_check(out, "Maximum Force", s->fmax, oc * GDFT_OPT_FMAX);
    print_check(out, "RMS     Force", s->frms, oc * GDFT_OPT_FRMS);
    print_check(out, "Maximum Displacement", s->dmax, oc * GDFT_OPT_DMAX);
    print_check(out, "RMS     Displacement", s->drms, oc * GDFT_OPT_DRMS);
    if (m)
        fprintf(out, " Predicted change in Energy=%s\n", d_form(m->pred, 6, a, sizeof(a)));
    const int stopped = !s->converged && s->step >= s->maxstep;
    if (s->converged)
        fprintf(out, " Optimization completed.\n    -- Stationary point found.\n");
    if (stopped)
        fprintf(out, " Optimization stopped.\n    -- Number of steps exceeded,  NStep=%4d\n"
                     "    -- Flag reset to prevent archiving.\n",
            s->step);
    if (l && full && (s->converged || stopped))
        print_table(out, stopped ? " Non-Optimized Parameters " : "   Optimized Parameters   ", l, m->crd, m->nq, m->q,
            m->grad);
    fprintf(out, "%s\n\n", RULE);
    fflush(out);
    free(l);
}
