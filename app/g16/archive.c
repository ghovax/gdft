/* The end of a normally terminated step in Gaussian's layout: the archive entry and the quotation. */
#include "build_id.h"
#include "g16.h"
#include <ctype.h>
#include <limits.h>
#include <math.h>
#include <stdarg.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define BOHR_ANG 1.8897261246257702

enum { WIDTH = 70 };

typedef struct {
    char *text;
    size_t len, cap;
    int failed;
} entry_t;

static void add(entry_t *e, const char *fmt, ...) {
    va_list ap;
    for (;;) {
        va_start(ap, fmt);
        const int put = vsnprintf(e->text + e->len, e->cap - e->len, fmt, ap);
        va_end(ap);
        if (put >= 0 && (size_t)put < e->cap - e->len) {
            e->len += (size_t)put;
            return;
        }
        char *more = put < 0 ? NULL : realloc(e->text, 2 * e->cap + (size_t)put);
        if (!more) {
            e->failed = 1;
            return;
        }
        e->text = more, e->cap = 2 * e->cap + (size_t)put;
    }
}

/* fixed decimals without trailing zeros, as "0.", "0.1173" */
static void add_num(entry_t *e, double x, int dec) {
    char buf[40];
    if (fabs(x) < 0.5 * pow(10.0, -dec))
        x = 0.0;
    snprintf(buf, sizeof(buf), "%.*f", dec, x);
    size_t len = strlen(buf);
    while (len && buf[len - 1] == '0')
        buf[--len] = '\0';
    add(e, "%s", buf);
}

static void upper(char *s) {
    for (; *s; s++)
        *s = (char)toupper((unsigned char)*s);
}

/* "C2V[C2(O),SGV(H2)]" as "C02V [C2(O1),SGV(H2)]": two-digit orders in the group, explicit element counts */
static void add_group(entry_t *e, const char *frame) {
    const char *open = strchr(frame, '[');
    const char *end = open ? open : frame + strlen(frame);
    for (const char *c = frame; c < end; c++) {
        const int single = isdigit((unsigned char)*c) && (c == frame || !isdigit((unsigned char)c[-1])) && !isdigit((unsigned char)c[1]);
        add(e, "%s%c", single ? "0" : "", *c);
    }
    if (!open)
        return;
    add(e, " ");
    int depth = 0;
    for (const char *c = open; *c; c++) {
        depth += *c == '(', depth -= *c == ')';
        add(e, "%c", *c);
        /* an element symbol ends here when no lowercase letter or count follows */
        if (depth && isalpha((unsigned char)*c) && (isupper((unsigned char)c[1]) || c[1] == ')' || c[1] == '.'))
            add(e, "1");
    }
}

void g16_block_back(const g16_frame *f, const double *std, double *out) {
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) {
            double sum = 0.0;
            for (int k = 0; k < 3; k++)
                for (int l = 0; l < 3; l++)
                    sum += f->rot[3 * k + i] * std[3 * k + l] * f->rot[3 * l + j];
            out[3 * i + j] = sum;
        }
}

/* "ZeroPoint", "Thermal", "DipoleDeriv" and "Polar" of a harmonic analysis, in the input orientation */
static void add_response(entry_t *e, const g16_trace *t, const gdft_res *res) {
    double turned[9];
    add(e, "\\DipoleDeriv=");
    for (int a = 0; a < t->in->natm; a++) {
        g16_block_back(t->frame, res->freq->dipd + 9 * a, turned);
        for (int k = 0; k < 9; k++)
            add(e, "%s", a || k ? "," : ""), add_num(e, turned[k], 7);
    }
    g16_block_back(t->frame, res->freq->polar, turned);
    static const int LOWER[6] = { 0, 3, 4, 6, 7, 8 };
    add(e, "\\Polar=");
    for (int k = 0; k < 6; k++)
        add(e, "%s", k ? "," : ""), add_num(e, turned[LOWER[k]], 7);
}

/* force constants by rows of the lower triangle, then the gradient */
static void add_derivs(entry_t *e, const g16_trace *t, const gdft_res *res) {
    const int natm = t->in->natm, nx = 3 * natm;
    add(e, "\\NImag=%d\\\\", t->nimag);
    for (int i = 0; i < nx; i++)
        for (int j = 0; j <= i; j++) {
            double block[9], turned[9];
            for (int a = 0; a < 3; a++)
                for (int b = 0; b < 3; b++)
                    block[3 * a + b] = res->freq->hess[(i / 3 * 3 + a) * nx + j / 3 * 3 + b];
            g16_block_back(t->frame, block, turned);
            add(e, "%s", i ? "," : ""), add_num(e, turned[3 * (i % 3) + j % 3], 8);
        }
    double grad[3 * GJF_MAXATM];
    g16_frame_back(t->frame, natm, res->grad, 0, grad);
    add(e, "\\\\");
    for (int i = 0; i < nx; i++)
        add(e, "%s", i ? "," : ""), add_num(e, grad[i], 8);
}

/* the map of frame f applied to the rows and columns of a symmetric tensor */
static void tensor_back(const g16_frame *f, const double *std, double *out) {
    const int at[3][3] = { { 0, 3, 4 }, { 3, 1, 5 }, { 4, 5, 2 } }; /* order XX, YY, ZZ, XY, XZ, YZ */
    double full[9], half[9], turned[9];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            full[3 * i + j] = std[at[i][j]];
    g16_frame_back(f, 3, full, 0, half);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            turned[3 * i + j] = half[3 * j + i];
    g16_frame_back(f, 3, turned, 0, full);
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            out[at[i][j]] = full[3 * i + j];
}

static void add_properties(entry_t *e, const g16_trace *t, const gdft_res *res) {
    const gjf_job *in = t->in;
    const gdft_prop *p = res->prop;
    const int state = p->nirr ? g16_state_irr(p, p->irr, in->unres ? p->irr_b : NULL) : -1;
    if (state >= 0)
        add(e, "\\State=%d-%s", in->mult, p->irr_name[state]);
    add(e, "\\HF=");
    add_num(e, res->energy, 7);
    if (in->unres) {
        add(e, "\\S2=");
        add_num(e, res->s2, 6);
        add(e, "\\S2-1=0.\\S2A=");
        add_num(e, res->s2a, 6);
    }
    add(e, "\\RMSD=%.3e", res->scf_rmsd);
    const int freq = in->freq && res->freq;
    if (in->work == GJF_FORCE || in->work == GJF_OPT || freq) {
        double sum = 0.0;
        for (int i = 0; i < 3 * in->natm; i++)
            sum += res->grad[i] * res->grad[i];
        add(e, "\\RMSF=%.3e", sqrt(sum / (3 * in->natm)));
    }
    if (freq) {
        add(e, "\\ZeroPoint=");
        add_num(e, t->zpe, 7);
        add(e, "\\Thermal=");
        add_num(e, t->thermal, 7);
    }
    if (in->exc)
        return;
    const double dip[3] = { p->mom[0], p->mom[1], p->mom[2] };
    double given[3], quad[6];
    g16_frame_back(t->frame, 1, dip, 0, given);
    add(e, "\\Dipole=");
    for (int k = 0; k < 3; k++)
        add_num(e, given[k], 7), add(e, "%s", k < 2 ? "," : "");
    if (freq)
        add_response(e, t, res);
    double traceless[6];
    const double avg = (p->mom[3] + p->mom[4] + p->mom[5]) / 3.0;
    for (int k = 0; k < 6; k++)
        traceless[k] = p->mom[3 + k] - (k < 3 ? avg : 0.0);
    tensor_back(t->frame, traceless, quad);
    add(e, "\\Quadrupole=");
    for (int k = 0; k < 6; k++)
        add_num(e, quad[k], 7), add(e, "%s", k < 5 ? "," : "");
}

int g16_print_archive(const g16_trace *t, const gdft_res *res, const double *xyz) {
    const gjf_job *in = t->in;
    entry_t e = { .cap = 4096 };
    if (!(e.text = malloc(e.cap)))
        return -1;
    char host[256] = "", user[64] = "", date[32] = "", formula[256];
    if (gethostname(host, sizeof(host) - 1))
        host[0] = '\0';
    host[strcspn(host, ".")] = '\0';
    const char *name = getenv("USER");
    snprintf(user, sizeof(user), "%s", name ? name : "");
    upper(host), upper(user);
    const time_t now = time(NULL);
    struct tm tm;
    if (localtime_r(&now, &tm))
        strftime(date, sizeof(date), "%e-%b-%Y", &tm);
    g16_formula(in, 1, formula, sizeof(formula));
    const char *type = in->work == GJF_OPT ? "FOpt"
        : in->work == GJF_FORCE            ? "Force"
        : in->freq                         ? "Freq"
                                           : "SP";
    char method[32];
    if (!in->exc)
        snprintf(method, sizeof(method), "%s", g16_method_job(in, in->unres));
    else {
        const char *kind = in->exc == 1 ? "TD" : in->func == GJF_HF ? "CIS"
                                                                    : "TDA";
        const char *window = in->full ? "Full" : "FC";
        if (in->func == GJF_HF)
            snprintf(method, sizeof(method), "R%s-%s", kind, window);
        else
            snprintf(method, sizeof(method), "%s %s-%s", g16_method_job(in, 0), kind, window);
    }
    add(&e, "1\\1\\GINC-%s\\%s\\%s\\%s\\%s\\%s\\%s\\0\\\\%s\\\\%s\\\\%d,%d", host, type, method, in->label, formula, user,
        date + (date[0] == ' '), in->route, in->title, in->charge, in->mult);

    double given[3 * GJF_MAXATM];
    g16_frame_back(t->frame, in->natm, xyz, 1, given);
    for (int a = 0; a < in->natm; a++) {
        add(&e, "\\%s", g16_symbol(in->z[a]));
        /* the input geometry carries the freeze code */
        if (in->work != GJF_OPT)
            add(&e, ",0");
        for (int k = 0; k < 3; k++)
            add(&e, ","), add_num(&e, given[3 * a + k] / BOHR_ANG, 10);
    }
    add(&e, "\\\\Version=%s", G16_BUILD);
    add_properties(&e, t, res);

    double now_xyz[3 * GJF_MAXATM];
    for (int i = 0; i < 3 * in->natm; i++)
        now_xyz[i] = (double)xyz[i];
    gdft_pg pg;
    add(&e, "\\PG=");
    if (in->nosymm) {
        add(&e, "C01 [X(%s)]", formula);
    } else {
        if (gdft_pg_find(in->natm, in->z, now_xyz, t->bl, GDFT_PG_TOL, &pg))
            pg = t->frame->pg;
        add_group(&e, pg.frame);
    }
    if (in->freq && res->freq) {
        add_derivs(&e, t, res);
        add(&e, "\\\\\\@");
    } else {
        add(&e, "\\\\@");
    }
    if (!e.failed) {
        for (size_t i = 0; i < e.len; i += WIDTH)
            fprintf(t->out, " %.*s\n", WIDTH, e.text + i);
        fprintf(t->out, "\n\n NATURE IS PLEASED WITH SIMPLICITY.\n\n                                   -- ISAAC NEWTON\n");
        fflush(t->out);
    }
    free(e.text);
    return e.failed ? -1 : 0;
}
