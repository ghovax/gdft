/* Unified Cartesian, Z-matrix, and mixed geometry parser with dummy atoms and symbolic variables. */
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

/* one molecule row (Cartesian or Z-matrix) before variables are resolved and dummy atoms stripped */
typedef struct {
    int z; /* 0 for a dummy atom (X / XX) */
    int is_zmat;
    int nref;
    int ref[3];
    int fmt; /* 0 dihedral, +1/-1 second bond angle */
    char val[3][NAME_CAP];
    char label[NAME_CAP];
    char full_label[NAME_CAP];
    gjf_ameta meta;
    int oniom_layer, oniom_link_host, oniom_link_z;
    double oniom_link_scale;
} zrow_t;

static int is_var_hdr(const char *s) {
    return !strncasecmp(s, "variables", 9) || !strncasecmp(s, "constants", 9);
}

static int zref(gjf_rd *rd, const char *tok, const zrow_t *rows, int row, int *out) {
    int i;
    if (gjf_int(tok, &i)) {
        if (i < 1 || i > row)
            return gjf_fail(rd, "Z-matrix row %d refers to atom %s", row + 1, tok);
        *out = i - 1;
        return 0;
    }
    for (i = 0; i < row; i++)
        if (!strcasecmp(tok, rows[i].label) || !strcasecmp(tok, rows[i].full_label))
            return *out = i, 0;
    return gjf_fail(rd, "Z-matrix row %d refers to unknown atom %s", row + 1, tok);
}

static void set_labels(zrow_t *r, const char *tok) {
    snprintf(r->full_label, sizeof(r->full_label), "%.31s", tok);
    const char *op = strchr(tok, '(');
    if (op)
        snprintf(r->label, sizeof(r->label), "%.*s", (int)(op - tok < NAME_CAP - 1 ? op - tok : NAME_CAP - 1), tok);
    else
        snprintf(r->label, sizeof(r->label), "%.31s", tok);
}

static int parse_row(gjf_rd *rd, gjf_job *job, char tok[][TOK_CAP], int ntok, const char *line, zrow_t *rows, int row) {
    zrow_t *r = &rows[row];
    memset(r, 0, sizeof(*r));
    r->oniom_link_host = -1;
    r->oniom_link_z = 1;
    r->oniom_link_scale = 0.723886;
    if ((r->z = gjf_elem_meta(rd, job, tok[0], &r->meta)) < 0)
        return -1;
    set_labels(r, tok[0]);

    /* ONIOM Cartesian line: elem x y z H|M|L [link_el host_1based [scale]] */
    double tmp;
    if (job->oniom_layers > 0 && ntok >= 5 && gjf_num(tok[1], &tmp) && gjf_num(tok[2], &tmp) && gjf_num(tok[3], &tmp)) {
        const char *lt = tok[4];
        if (!strcasecmp(lt, "h"))
            r->oniom_layer = 0;
        else if (!strcasecmp(lt, "m"))
            r->oniom_layer = 1;
        else if (!strcasecmp(lt, "l"))
            r->oniom_layer = (job->oniom_layers == 2) ? 1 : 2;
        else
            return gjf_fail(rd, "ONIOM layer must be H, M, or L: %s", lt);
        if (ntok >= 7) {
            gjf_ameta lmeta;
            r->oniom_link_z = gjf_elem_meta(rd, job, tok[5], &lmeta);
            int h1 = 0;
            if (r->oniom_link_z < 1 || !gjf_int(tok[6], &h1) || h1 < 1)
                return gjf_fail(rd, "ONIOM link atom needs element and 1-based host: %s", line);
            r->oniom_link_host = h1 - 1;
            if (ntok >= 8 && !gjf_num(tok[7], &r->oniom_link_scale))
                return gjf_fail(rd, "bad ONIOM link scale: %s", tok[7]);
        }
        for (int k = 0; k < 3; k++)
            snprintf(r->val[k], NAME_CAP, "%.31s", tok[1 + k]);
        return 0;
    }

    /* Pure Cartesian: elem x y z */
    if (ntok == 4) {
        for (int k = 0; k < 3; k++)
            snprintf(r->val[k], NAME_CAP, "%.31s", tok[1 + k]);
        return 0;
    }

    /* 5-token row: either Cartesian with freeze flag (elem 0|-1 x y z) OR Z-matrix row 2 (elem i1 r i2 a) */
    if (ntok == 5) {
        int frozen = 0;
        if (gjf_int(tok[1], &frozen) && (frozen == 0 || frozen == -1)) {
            if (frozen && job->work == GJF_OPT)
                return gjf_fail(rd, "frozen atoms are not supported in Opt");
            r->meta.frozen = frozen;
            for (int k = 0; k < 3; k++)
                snprintf(r->val[k], NAME_CAP, "%.31s", tok[2 + k]);
            return 0;
        }
        if (row != 2)
            return gjf_fail(rd, "unsupported coordinate fields: %s", line);
    }

    /* Z-matrix row: 1, 3, 5, 7, or 8 tokens */
    int nref = -1;
    if (ntok == 1 && row == 0)
        nref = 0;
    else if (ntok == 3 && row >= 1)
        nref = 1;
    else if (ntok == 5 && row >= 2)
        nref = 2;
    else if ((ntok == 7 || ntok == 8) && row >= 3) {
        nref = 3;
        if (ntok == 8) {
            int fmt = 0;
            if (!gjf_int(tok[7], &fmt) || (fmt != 0 && fmt != 1 && fmt != -1))
                return gjf_fail(rd, "Z-matrix row %d has invalid format code: %s", row + 1, tok[7]);
            r->fmt = fmt;
        }
    } else {
        return gjf_fail(rd, "malformed geometry line %d: %s", row + 1, line);
    }

    r->is_zmat = 1;
    r->nref = nref;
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

static int unit(double *v) {
    const double len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (len < 1e-10)
        return -1;
    for (int k = 0; k < 3; k++)
        v[k] /= len;
    return 0;
}

static void cross(const double *a, const double *b, double *out) {
    for (int k = 0; k < 3; k++)
        out[k] = a[(k + 1) % 3] * b[(k + 2) % 3] - a[(k + 2) % 3] * b[(k + 1) % 3];
}

static double dot3(const double *a, const double *b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

/* Cartesians (Angstrom) of every row, dummy atoms included. */
static int zbuild(gjf_rd *rd, const zrow_t *rows, int n, const var_t *vars, int nvar, double *pos) {
    for (int i = 0; i < n; i++) {
        double *a = pos + 3 * i;
        memset(a, 0, 3 * sizeof(double));
        if (!rows[i].is_zmat) {
            for (int k = 0; k < 3; k++)
                if (resolve(rd, rows[i].val[k], vars, nvar, &a[k]))
                    return -1;
            continue;
        }
        const int nref = rows[i].nref;
        double v[3] = { 0.0, 0.0, 0.0 };
        for (int k = 0; k < nref; k++)
            if (resolve(rd, rows[i].val[k], vars, nvar, &v[k]))
                return -1;
        if (nref == 0)
            continue;
        if (!(v[0] > 0.0))
            return gjf_fail(rd, "Z-matrix row %d: bond length must be positive", i + 1);
        const double *b = pos + 3 * rows[i].ref[0];
        if (nref == 1) {
            a[0] = b[0], a[1] = b[1], a[2] = b[2] + v[0];
            continue;
        }
        if (!isfinite(v[1]))
            return gjf_fail(rd, "Z-matrix row %d: non-finite bond angle", i + 1);
        const double *c = pos + 3 * rows[i].ref[1];
        const double theta = v[1] * DEG_RAD;
        const double ct = cos(theta), st = sin(theta);
        double u[3];
        for (int k = 0; k < 3; k++)
            u[k] = c[k] - b[k];
        if (unit(u))
            return gjf_fail(rd, "Z-matrix row %d: coincident reference atoms", i + 1);
        if (nref == 2) {
            double w[3] = { fabs(u[0]) < 0.9 ? 1.0 : 0.0, fabs(u[0]) < 0.9 ? 0.0 : 1.0, 0.0 };
            const double ov = dot3(w, u);
            for (int k = 0; k < 3; k++)
                w[k] -= ov * u[k];
            unit(w);
            for (int k = 0; k < 3; k++)
                a[k] = b[k] + v[0] * (ct * u[k] + st * w[k]);
            continue;
        }
        const double *d = pos + 3 * rows[i].ref[2];
        if (rows[i].fmt == 0) {
            if (!isfinite(v[2]))
                return gjf_fail(rd, "Z-matrix row %d: non-finite dihedral angle", i + 1);
            if (fabs(st) < 1e-12) {
                for (int k = 0; k < 3; k++)
                    a[k] = b[k] + v[0] * ct * u[k];
                continue;
            }
            const double phi = v[2] * DEG_RAD;
            double w[3], s[3];
            for (int k = 0; k < 3; k++)
                w[k] = d[k] - c[k];
            const double over = dot3(w, u);
            for (int k = 0; k < 3; k++)
                w[k] -= over * u[k];
            if (unit(w))
                return gjf_fail(rd, "Z-matrix row %d: dihedral over three collinear atoms", i + 1);
            cross(w, u, s);
            for (int k = 0; k < 3; k++)
                a[k] = b[k] + v[0] * (ct * u[k] + st * (cos(phi) * w[k] + sin(phi) * s[k]));
        } else {
            if (!isfinite(v[2]))
                return gjf_fail(rd, "Z-matrix row %d: non-finite second angle", i + 1);
            double u2[3], nrm[3];
            for (int k = 0; k < 3; k++)
                u2[k] = d[k] - b[k];
            if (unit(u2))
                return gjf_fail(rd, "Z-matrix row %d: coincident reference atoms", i + 1);
            const double c12 = dot3(u, u2), s2 = 1.0 - c12 * c12;
            if (s2 < 1e-10)
                return gjf_fail(rd, "Z-matrix row %d: collinear reference atoms for two-angle format", i + 1);
            const double ca1 = cos(theta), ca2 = cos(v[2] * DEG_RAD);
            const double al = (ca1 - c12 * ca2) / s2, be = (ca2 - c12 * ca1) / s2;
            double ip[3];
            for (int k = 0; k < 3; k++)
                ip[k] = al * u[k] + be * u2[k];
            double rem = 1.0 - dot3(ip, ip);
            if (rem < -1e-7)
                return gjf_fail(rd, "Z-matrix row %d: impossible bond angles", i + 1);
            if (rem < 0.0)
                rem = 0.0;
            cross(u, u2, nrm);
            unit(nrm);
            const double h = rows[i].fmt * sqrt(rem);
            for (int k = 0; k < 3; k++)
                a[k] = b[k] + v[0] * (ip[k] + h * nrm[k]);
        }
    }
    return 0;
}

static int variables(gjf_rd *rd, var_t *vars, int *nvar, int opened) {
    char line[LINE_CAP], tok[MAXTOK][TOK_CAP];
    for (;;) {
        const char *at = rd->p;
        if (!gjf_line(rd, line))
            return 0;
        char *s = gjf_trim(line);
        if (is_var_hdr(s)) {
            opened = 1;
            continue;
        }
        if (!*s) {
            if (!opened)
                return 0;
            /* a Constants or Variables block may follow the blank line that closes the previous block */
            const char *mark = rd->p;
            const int more = gjf_line(rd, line) && is_var_hdr(gjf_trim(line));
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
    int n = 0, more = 1, nvar = 0, symbolic = 0, saw_hdr = 0, any_zmat = 0;
    while (more) {
        const int ntok = gjf_split(line, " \t,", tok);
        if (ntok < 1)
            return gjf_fail(rd, "malformed geometry line: %s", line);
        if (!strcasecmp(tok[0], "tv")) {
            if (ntok != 4)
                return gjf_fail(rd, "Tv requires x y z translation vector");
            if (job->n_tv >= 3)
                return gjf_fail(rd, "at most 3 Tv lattice vectors are supported");
            for (int k = 0; k < 3; k++) {
                double v = 0.0;
                if (!gjf_num(tok[1 + k], &v))
                    return gjf_fail(rd, "bad Tv coordinate: %s", tok[1 + k]);
                job->tv[3 * job->n_tv + k] = v * BOHR_ANG;
            }
            job->n_tv++;
        } else {
            if (n == GJF_MAXATM)
                return gjf_fail(rd, "more than %d atoms", GJF_MAXATM);
            if (parse_row(rd, job, tok, ntok, gjf_trim(line), rows, n))
                return -1;
            any_zmat |= rows[n].is_zmat;
            const int nval = rows[n].is_zmat ? rows[n].nref : 3;
            for (int k = 0; k < nval; k++) {
                double v;
                symbolic |= !gjf_num(rows[n].val[k], &v);
            }
            n++;
        }
        if (!gjf_line(rd, line)) {
            more = 0;
        } else if (gjf_blank(line)) {
            more = 0;
        } else if (is_var_hdr(gjf_trim(line))) {
            saw_hdr = 1;
            more = 0;
        }
    }
    if ((symbolic || saw_hdr) && variables(rd, vars, &nvar, saw_hdr))
        return -1;
    if (zbuild(rd, rows, n, vars, nvar, pos))
        return -1;
    job->zmatrix = any_zmat;
    for (int i = 0; i < n; i++) {
        if (rows[i].z == 0)
            continue;
        const int idx = job->natm;
        if (gjf_addat(rd, job, rows[i].z, pos + 3 * i))
            return -1;
        job->frag_idx[idx] = rows[i].meta.frag_idx;
        if (rows[i].meta.iso_mass > 0.0)
            job->iso_mass[idx] = rows[i].meta.iso_mass;
        job->oniom_layer[idx] = rows[i].oniom_layer;
        job->oniom_link_host[idx] = rows[i].oniom_link_host;
        job->oniom_link_z[idx] = rows[i].oniom_link_z;
        job->oniom_link_scale[idx] = rows[i].oniom_link_scale;
    }
    return 0;
}

int gjf_mol(gjf_rd *rd, gjf_job *job, char *line) {
    zrow_t *rows = calloc(GJF_MAXATM, sizeof(*rows));
    var_t *vars = malloc(MAXVAR * sizeof(*vars));
    double *pos = malloc(3 * GJF_MAXATM * sizeof(*pos));
    const int status = rows && vars && pos ? read_mat(rd, job, line, rows, vars, pos) : gjf_fail(rd, "out of memory");
    free(rows), free(vars), free(pos);
    return status;
}

int gjf_zmat(gjf_rd *rd, gjf_job *job, char *line) {
    return gjf_mol(rd, job, line);
}
