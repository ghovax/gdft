/* Z-matrix geometry with symbolic variables. */
#include "parse.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#define DEG_RAD 0.017453292519943295

enum { MAXVAR = 3 * GJF_MAXATM,
    NAME_CAP = 32 };

typedef struct {
    char name[NAME_CAP];
    double val;
} var_t;

/* one Z-matrix row before the variables are known */
typedef struct {
    int z; /* 0 for a dummy atom */
    int ref[3];
    char val[3][NAME_CAP];
    char label[NAME_CAP];
} zrow_t;

static int zref(gjf_rd *rd, const char *tok, const zrow_t *rows, int row, int *out) {
    int i;
    if (gjf_int(tok, &i)) {
        if (i < 1 || i > row)
            return gjf_fail(rd, "Z-matrix row %d refers to atom %s", row + 1, tok);
        *out = i - 1;
        return 0;
    }
    for (i = 0; i < row; i++)
        if (!strcasecmp(tok, rows[i].label))
            return *out = i, 0;
    return gjf_fail(rd, "Z-matrix row %d refers to unknown atom %s", row + 1, tok);
}

static int zrow(gjf_rd *rd, gjf_job *job, char tok[][TOK_CAP], int ntok, zrow_t *rows, int row) {
    zrow_t *r = &rows[row];
    const int nref = row < 3 ? row : 3;
    int format = 0;
    if (ntok == 8 && nref == 3 && gjf_int(tok[7], &format) && format == 0)
        ntok = 7;
    if (ntok != 1 + 2 * nref)
        return gjf_fail(rd, "Z-matrix row %d has the wrong number of fields", row + 1);
    memset(r, 0, sizeof(*r));
    if ((r->z = gjf_elem(rd, job, tok[0])) < 0)
        return -1;
    snprintf(r->label, sizeof(r->label), "%.31s", tok[0]);
    for (int k = 0; k < nref; k++) {
        if (zref(rd, tok[1 + 2 * k], rows, row, &r->ref[k]))
            return -1;
        for (int j = 0; j < k; j++)
            if (r->ref[j] == r->ref[k])
                return gjf_fail(rd, "Z-matrix row %d repeats a reference atom", row + 1);
        snprintf(r->val[k], NAME_CAP, "%.31s", tok[2 + 2 * k]);
    }
    return 0;
}

static int resolve(gjf_rd *rd, const char *s, const var_t *vars, int nvar, double *out) {
    if (gjf_num(s, out))
        return 0;
    const double sign = *s == '-' ? -1.0 : 1.0;
    if (*s == '-' || *s == '+')
        s++;
    for (int i = 0; i < nvar; i++)
        if (!strcasecmp(s, vars[i].name))
            return *out = sign * vars[i].val, 0;
    return gjf_fail(rd, "undefined Z-matrix variable: %s", s);
}

static void unit(double *v) {
    const double len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    for (int k = 0; k < 3; k++)
        v[k] /= len;
}

static void cross(const double *a, const double *b, double *out) {
    for (int k = 0; k < 3; k++)
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
}

/* Cartesians (Angstrom) of every row, dummy atoms included. */
static int zbuild(gjf_rd *rd, const zrow_t *rows, int n, const var_t *vars, int nvar, double *pos) {
    for (int i = 0; i < n; i++) {
        double *a = pos + 3 * i, v[3] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < (i < 3 ? i : 3); k++)
            if (resolve(rd, rows[i].val[k], vars, nvar, &v[k]))
                return -1;
        memset(a, 0, 3 * sizeof(double));
        if (i == 0)
            continue;
        if (!(v[0] > 0.0))
            return gjf_fail(rd, "Z-matrix row %d: bond length must be positive", i + 1);
        const double *b = pos + 3 * rows[i].ref[0];
        if (i == 1) {
            a[2] = v[0];
            continue;
        }
        if (!(v[1] >= 0.0 && v[1] <= 180.0))
            return gjf_fail(rd, "Z-matrix row %d: angle outside 0 to 180", i + 1);
        const double *c = pos + 3 * rows[i].ref[1];
        const double theta = v[1] * DEG_RAD, phi = v[2] * DEG_RAD;
        double u[3], w[3] = { 1.0, 0.0, 0.0 }, s[3] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < 3; k++)
            u[k] = c[k] - b[k];
        unit(u);
        if (i > 2) {
            const double *d = pos + 3 * rows[i].ref[2];
            double over = 0.0, len = 0.0;
            for (int k = 0; k < 3; k++)
                w[k] = d[k] - c[k], over += w[k] * u[k];
            for (int k = 0; k < 3; k++)
                w[k] -= over * u[k], len += w[k] * w[k];
            if (len < 1e-10)
                return gjf_fail(rd, "Z-matrix row %d: dihedral over three collinear atoms", i + 1);
            unit(w);
            cross(w, u, s);
        }
        for (int k = 0; k < 3; k++)
            a[k] = b[k] + v[0] * (cos(theta) * u[k] + sin(theta) * (cos(phi) * w[k] + sin(phi) * s[k]));
    }
    return 0;
}

static int variables(gjf_rd *rd, var_t *vars, int *nvar) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    int opened = 0; /* the blank line or the header that ends the matrix may precede the first name */
    for (;;) {
        const char *at = rd->p;
        if (!gjf_line(rd, line))
            return 0;
        char *s = gjf_trim(line);
        if (!strncasecmp(s, "variables", 9) || !strncasecmp(s, "constants", 9)) {
            opened = 1;
            continue;
        }
        if (!*s) {
            if (!opened)
                return 0;
            /* a Constants block may follow the blank line that closes Variables */
            const char *mark = rd->p;
            const int more = gjf_line(rd, line) && !strncasecmp(gjf_trim(line), "constants", 9);
            rd->p = mark;
            if (!more)
                return 0;
            continue;
        }
        const int n = gjf_split(s, " \t=,", tok);
        double v;
        if (n != 2 || !gjf_num(tok[1], &v)) {
            rd->p = at;
            return gjf_fail(rd, "malformed Z-matrix variable: %s", s);
        }
        if (*nvar == MAXVAR)
            return gjf_fail(rd, "too many Z-matrix variables");
        snprintf(vars[*nvar].name, NAME_CAP, "%.31s", tok[0]);
        vars[(*nvar)++].val = v;
        opened = 1;
    }
}

static int read_mat(gjf_rd *rd, gjf_job *job, char *line, zrow_t *rows, var_t *vars, double *pos) {
    char tok[MAXTOK][TOK_CAP];
    int n = 0, more = 1, nvar = 0, symbolic = 0;
    while (more) {
        const int ntok = gjf_split(line, " \t,", tok);
        if (n == GJF_MAXATM)
            return gjf_fail(rd, "more than %d atoms", GJF_MAXATM);
        if (ntok < 1)
            return gjf_fail(rd, "malformed Z-matrix line: %s", line);
        if (zrow(rd, job, tok, ntok, rows, n))
            return -1;
        for (int k = 0; k < (n < 3 ? n : 3); k++) {
            double v;
            symbolic |= !gjf_num(rows[n].val[k], &v);
        }
        n++;
        more = gjf_line(rd, line) && !gjf_blank(line) && strncasecmp(gjf_trim(line), "variables", 9) && strncasecmp(gjf_trim(line), "constants", 9);
    }
    if (symbolic && variables(rd, vars, &nvar))
        return -1;
    if (zbuild(rd, rows, n, vars, nvar, pos))
        return -1;
    for (int i = 0; i < n; i++)
        if (gjf_addat(rd, job, rows[i].z, pos + 3 * i))
            return -1;
    return 0;
}

int gjf_zmat(gjf_rd *rd, gjf_job *job, char *line) {
    zrow_t *rows = malloc(GJF_MAXATM * sizeof(*rows));
    var_t *vars = malloc(MAXVAR * sizeof(*vars));
    double *pos = malloc(3 * GJF_MAXATM * sizeof(*pos));
    const int status = rows && vars && pos ? read_mat(rd, job, line, rows, vars, pos) : gjf_fail(rd, "out of memory");
    free(rows), free(vars), free(pos);
    return status;
}
